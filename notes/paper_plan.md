# Paper plan (fresh rewrite, started 2026-09-03)

## WORKFLOW CHANGE (Ruey, 2026-09-10) — ONE-SHOT GENERATION

**No incremental .tex maintenance.** Iterating tex files as ideas evolve
produced stale drafts twice; both were deleted. Instead: every settled idea,
canonical formalized text, and section plan is recorded in
**`notes/paper_content_bank.md`** (+ this file), and the whole paper is
generated in ONE SHOT when Ruey gives the go. Do not create `paper/` before
then.

Decisions in force (2026-09-10):
- **Method = the code as it stands** (alt_iters=3, 2-sign, K=200/n_s=2000).
  G2 is closed by fiat: describe the lib, don't speculate.
- **Nothing checkpoint-dependent gets written**: §V (data) and §VI
  (experiments) stay blank until the v69-vs-v73(-vs-both) decision.
- Benchmarks are now ScanNet++ mono→LiDAR (29), KITTI full (5), KITTI
  submaps (14); 7-Scenes/NCLT dropped (NCLT → limitation paragraph).
- Intro gains the ICP-basin global-search argument.
- Ruey's formalized Preliminaries + Method text is CANONICAL — stored
  verbatim in the content bank with reconciliation notes.

Historical decisions (2026-09-03, superseded where noted):
- Fresh rewrite (the Overleaf copy is v19-era) — still true; delivery is now
  the one-shot generation.
- G1 checkpoint gate — still open, now v69/v73-shaped.

## Number discipline (the "clean" part)

No number is ever hand-typed into prose or tables.

1. `tools/paper_results.py` (to be written; wraps `full_results.py`,
   `baseline_grid.py`, `eval_matcher_gt.py`, `eval_ransac_noisy.py`, timing
   probes) writes `results/paper_final/results.json` + one generated LaTeX
   fragment per table into `paper/gen/*.tex`.
2. Tables in `paper/main.tex` are `\input{gen/...}` only.
3. Until G1/G2 close, fragments are generated from the **v54 caches** and every
   affected number renders via a `\blank`-style macro `\pend{<v54 value>}` so
   pending numbers are visibly provisional in the PDF.
4. After G1: re-cache the frozen checkpoint ONCE (matcher forwards don't
   reproduce across sessions) as `scratchpad_{7s,kitti,kitti_monobest}_final.pkl`,
   re-run the generator, `\pend` → plain. All seeds ≥5, report mean±std
   (seed-noise rule: 7S @5 moves ±2 pairs on seed alone).

## Phases (revised 2026-09-10 for the one-shot workflow)

- **Pre-writing (now):** accumulate everything in `notes/paper_content_bank.md`
  — canonical text, section plans, reconciliation notes — plus the verified
  bib (`notes/literature_refs.bib`) and this plan.
- **Gate:** checkpoint decision (v69/v73/both) unblocks §V + §VI content.
- **One-shot generation (on Ruey's go):** emit the complete `paper/` in a
  single pass from the bank; Ruey ports to Overleaf and revises there.
- **Numbers:** unchanged discipline — generated fragments, ≥5 paired seeds,
  `\pend` for anything provisional at generation time.

## ICRA 2027 rules (verified 2026-09-04, official CFP)

- **8 pages MAX, all-inclusive** (text+figs+tables+ack+REFERENCES); over-length
  = returned without review. Refs will eat ~0.8 p → ~7.2 p of content.
- **Deadline Sept 15, 2026, 11:59 PST** (PaperPlaza). NOT AoE.
- **Double-anonymous**: strip project-page/GitHub links (commit 7945cae added
  them to docs — the submission copy must not carry them), no author block,
  own prior work in third person, no acknowledgments section.
- Optional video ≤180 s / ≤20 MB MP4; windows now–Sept 9 and Sept 17–22.

## Structure (agreed with Ruey 2026-09-04) + page budget

| § | Section | ~pages |
|---|---|---|
| I | Introduction (teaser fig, 3 contributions) | 1.0 |
| II | Related Work | 0.6 |
| III | Preliminaries — Plücker `[m;d]` + Sim(3) action + sign ambiguity; affine Grassmannian G(2,4) + principal angles (shared by matcher AND solver — define once); problem statement at the end | 0.7 |
| IV | Method: **A. Matcher**, **B. Sim(3) Solver** | 2.0 (A 0.75, B 1.25) |
| V | Synthetic Data Generation (small; carries the data-not-architecture contribution) | 0.5 |
| VI | Experiments | 2.3 |
| VII | Conclusion | 0.25 |
| — | References | 0.8 |

Rationale: §IV = exactly what runs at test time; §V = how the matcher got its
weights (clean deployment/training split). §IV-B sprawl discipline: secondary
measured material (sign-gate analysis, GPU split, timing breakdown) goes to
experiment ablation prose or gets cut.

## Story skeleton (section → claim → evidence)

**SCOPE (Ruey 2026-09-04): the paper targets CROSS-MODAL MAP REGISTRATION IN
GENERAL; line maps are the representation we PICK and motivate in the intro
(appearance gap → need a shared geometric currency → lines exist in every
modality). Title: "Scale-Aware Cross-Modal Map Registration" (no "line maps"
in the title). Matches the 2026-08-20 modality-study framing memory.**

1. **I Intro.** Para 1: the general cross-modal problem + its two structural
   obstacles (appearance gap, scale gap ⇒ Sim(3)); nobody registers two maps
   under Sim(3). Para 2: the representation choice — lines as the shared
   geometric currency (every modality produces them; compact; same physical
   structure observable by all sensors). Then contributions: (a) scale
   collapse of SE(3) line matchers is a *data* problem, not architecture —
   ScalePluckerNet; (b) on repetitive structure consensus maximization
   returns a confidently wrong pose; position-aware G(2,4) whole-map scoring
   overcomes it — `solve_sim3`; (c) cross-modal Sim(3) benchmark: 7-Scenes
   RGB-D↔mono, KITTI LiDAR↔mono (+14 submaps, matcher-free stress sets).
2. **II Related work.** LEAD with cross-modal registration (4 families,
   nobody does map↔map Sim(3); extra-sensor methods resolve scale so they're
   out of scope), then shared representations across modalities (why lines),
   then line matching (PlueckerNet, GraffMatch — same embedding, SE(3)-only,
   pairwise invariant not descriptor), Bartoli line motion, Umeyama/TEASER
   point reduction, line SLAM as map source.
3. **III Preliminaries.** Plücker convention, Sim(3) action, sign ambiguity;
   G(2,4) embedding + principal angles; problem statement.
4. **IV-A Matcher (UPDATED 2026-09-04 — code cleaned, canon REMOVED).**
   Sign ambiguity vanishes BY CONSTRUCTION: the Grassmannian projector
   P = YY^T is invariant to [m;d]→[-m;-d] (measured 0.000e+00), so hemisphere
   canon AND sign_inv were deleted from the matcher path; the canon/sign_inv
   rotation sweep becomes ablation/history evidence. Unit-invariance also by
   construction (query-moment-std whitening; α cancels exactly; scale RATIO
   survives). Encoder = one config (model.py 364 lines): Sim(3)-INVARIANT
   graff k-NN graph (equivariant origin c, σ-norm, λ=σ·1 measured inert
   c∈[0.5,3]) + scale-CARRYING rawgeo node features (σ=1) → 20-D edge vec →
   conv32 → mean-pool → MLP128 → 12-layer self/cross GNN → Sinkhorn (balanced,
   learned marginals; dustbin rejected). Loss: balanced BCE + matchability 0.2.
   Negative results: geo-attn, wavelets, two-graph, explicit angle channels
   (proven redundant: <f_j,f_i>=cos²t1+cos²t2), max/min pool, width 16/64.
5. **IV-B Estimator.** `solve_sim3` pipeline exactly as shipped: α-prenorm
   → top-K → 2-line samples → skew observability gate → 2-sign proposal →
   Procrustes + joint (t,s) → closed-form alternation → cost filter → G(2,4)
   inlier-count scoring. Prior-free, clamp-free (why: G(2,4) can't reward
   collapsed scale). False-consensus analysis is the intellectual core.
   [G2 flips: alt_iters sentence; 2sign vs resa paragraph — draft 2sign,
   keep the sin(θ) residual analysis as ablation text either way.]
6. **V Training data — ZERO-SHOT framing (Ruey, 2026-09-04).** Opening
   motivation, in order: (a) real GT correspondence supervision is unobtainable
   at label quality — GT Sim(3) is itself estimated (measured 2-13 m mono warp
   needing drift correction, span RMSE up to 7 m), the 15°/1 m gate mislabels
   and biases toward easy matches, ~8° cross-modal noise floor, tens of pairs
   only, and real fine-tuning (v23) didn't transfer across sequences;
   (b) lines make synthesis sufficient — a line map is pure geometry (N×6,
   |d|=1, m·d=0), no appearance/texture/rendering, so the whole domain gap
   reduces to measurable geometric statistics (fragmentation, endpoint noise,
   overlap, sign flips, drift) injectable procedurally: image synthesis needs a
   renderer, line-map synthesis needs only basic geometry; (c) hence zero-shot:
   trained purely synthetic, real data used ONLY for noise calibration +
   checkpoint selection. One forward-pointing sentence in the intro
   contributions. rawgeo gives the section teeth: v54 has no built-in scale
   normalization, so training coverage IS the mechanism.
   Then: found8 generator (full SO(3), scale [0.25,32]/[3,100], trajectory
   drift, ×1.5 size grid); v19-vs-v41 lesson (8.1% regime coverage;
   specialist-in-distribution fallacy) as data-not-architecture evidence;
   scale-extrapolation k-sweep (rawgeo collapses ~50× outside range) as the
   honest coverage limitation of the zero-shot claim.
   NEW 2026-09-04 (see attic/2026-10-31_cleanup/docs/scalepluckernet_dataset_flags.md): (a) LIVE per-epoch generation
   (Sim3LiveData — no fixed dataset, no repetition; v63 measured the 50k-subset
   repetition cost at −1.98) — a nice "synthesis is cheap enough to never
   repeat a pair" sentence; (b) SOUND=1 coverage-corrected sampling — rotation
   MIXTURE (half uniform, half log-uniform in angle), support UNCHANGED, 7S
   regime coverage 8.0%→15.4% — importance sampling, explicitly NOT v19's cap.
   ⚠ SOUND is untrained as of 2026-09-04: no benchmark evidence yet; goes in
   the paper ONLY if a SOUND-trained checkpoint wins G1.
7. **VI Experiments.**
   - Main table: matcher-fed / matcher-free / oracle rows ← `full_results.py`.
   - Matcher×solver grid ← `baseline_grid.py` (our solver wins every column;
     consensus solvers ≤5/37).
   - Matcher-free stress (10/15/20% inlier) ← `eval_ransac_noisy.py`.
   - Matcher metrics P@200 ← `eval_matcher_gt.py`.
   - Ablations: architecture rejections table (§2 CLAUDE.md), dustbin
     (calibrates but doesn't convert — per-pair vs inter-pair errors),
     alt_iters, sign handling, prenorm necessity, E2E structural failure.
   - Timing: ~60 ms/pair CPU indoor; GPU option.
   - Limitations, stated plainly: submap scramble 0/14 (matcher-bound),
     seed noise ±2, GT noise floor on submaps.
8. **VII Conclusion.**

## Figures

- `fig:pipeline` — two-component overview (rework from old paper if salvageable
  from git history).
- `fig:false_consensus` — the core mechanism illustration (repetitive structure,
  wrong-pose consensus vs G(2,4) whole-map score).
- `fig:qual_indoor`, `fig:qual_kitti` — qualitative registrations (viz tooling
  exists under `viz/`? verify in P3).
- `fig:rot_retention` — inlier retention vs applied rotation (v19 cliff at 90°
  vs canon flat) — cheap, already measured, strong.
- Possibly scale-extrapolation k-sweep as a small plot instead of a table.

## Gates

- **G1 (Wenjun): checkpoint.** v54 / v61_k24 / v62_kprop / one more run.
- **G2 (Wenjun): solver freeze.** alt_iters 1|3; 2sign|resa.
- Deadline CONFIRMED: Sept 15, 2026, 11:59 PST — 11 days from 2026-09-04.
  G1/G2 must close by ~Sept 10 to leave time for final caches + regeneration.
