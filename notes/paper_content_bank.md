# Paper content bank — canonical text + section plans for the ONE-SHOT generation

**Workflow (Ruey, 2026-09-10): no incremental .tex maintenance.** Ideas and
settled text are recorded HERE (and in notes/paper_plan.md); the full paper is
generated in ONE SHOT when Ruey says go. Do not create paper/ before then.

Companions: `notes/paper_plan.md` (structure, page budget, ICRA rules, number
discipline), `notes/literature_survey.md` + `notes/literature_refs.bib`
(verified citations), `baselines/PROTOCOL.md`, memory `project-paper-icra2027`.

## ⚠ FINAL METHOD (Ruey 2026-10-31, "the method is finalized") — OVERRIDES everything below

Everything after this section predates the final method. Where it disagrees, THIS section wins; numbers below are
history (KITTI tables, 7-Scenes, v74/v89 results, the alpha normalization, per-cell solver configs) and are NOT to
appear in the paper. Current facts live in CLAUDE.md §1–§3.

- **No system name.** "SCALAR" is dropped (also the anonymity risk noted under Decisions). Title stays
  "Scale-Aware Cross-Modal Map Registration via Structured Geometric Features".
- **Cells** (replace KITTI / 7-Scenes): ScanNet++ (Faro mesh crease edges → Structure-PLP-SLAM mono, 809 pairs);
  Oxford Spires (TLS → mono, full walks 16 / time-quarter submaps 55); SISIFOS space (CAD, flash-LiDAR same pass,
  flash-LiDAR other pass → mono, 65 each). Metrics: med e_R / rot<5 / rot<10 / strict (rot<5 and scale err <10%).
- **Line protocol:** every raw segment is a line, no merging; uniform pair-seeded sample of 5000 per map. Measured
  with a GT oracle (15% inliers, cap 4000): merging does not help indoors/space (ScanNet++ strict 673 merged vs 660
  raw; space 51–57 vs 56–59) but does outdoors (Spires submap 37 vs 30, full 15 vs 10) because raw TLS-scale maps
  (7k–47k segments) lose 90–95% of their GT to the cap — state it as a limitation.
- **Matcher encoder (v2, ordinal shape context):** per line, direction d and foot point q from the map's
  least-squares centre; neighbours ranked by foot-point distance (an order needs no scale); 8 quantile shells
  (1/512 … the far quarter); per pair the three squared cosines of (dᵢ,dⱼ), (dᵢ,u), (dⱼ,u) and the signed triple
  product (dᵢ·dⱼ)(dᵢ·u)(dⱼ·u); per shell Fourier means cos 2kθ (k ≤ 4), joint terms, triple-product mean/std → 216 →
  MLP → 128. Exactly Sim(3)- and sign-invariant, no normalization. Then 12 self/cross attention layers, balanced
  Sinkhorn, loss = plan BCE only. Semantic3D top-200 ablation ladder (PlueckerNet's test pairs): v1 23.73 → Fourier
  24.33 → joint 24.47 → MLP 256 24.69 → foot order 24.79 → triple product 25.09.
- **Training data (fsp8):** no scene types — random compositions of geometric primitives; every nuisance factor
  drawn from ONE range shared by all scenes and wider than the real cells, the shared region's centre anywhere;
  cap 4000. Final run: v113_fsp8.
- **Solver (frozen 2026-10-29):** topk 300, 3000 two-line samples gated by |d₁×d₂| > 0.3, Kabsch + 180° flip, (t,s)
  closed form, most G(2,4) inliers wins, 3 refit steps with the Sx/L scale-collapse stop; ONE configuration for
  every cell, no normalization (alpha is gone), no scale prior.
- **Why 2-line samples need the skew gate (our derivation; no source states it):** with R fixed,
  s R mᵢ + t × dᵢ' = mᵢ' is 4 equations in (t,s), null space {(τ,σ): σ R mᵢ + τ × dᵢ' = 0}. σ = 0 forces τ = 0
  unless the lines are parallel (translation along d and rotation about d free). σ ≠ 0 means both lines pass
  through c = τ/σ — they intersect, and the homothety about c fixes both, so scale is unobservable. Skew lines give
  a unique solution up to the 180° flip; near-degenerate errors scale as ε/|d₁×d₂| (rotation) and noise/h (scale,
  h = line distance). The gate |d₁×d₂| removes parallel pairs only; coplanarity (ω = d₁·m₂ + d₂·m₁ = ±|d₁×d₂| h)
  carries length units, so no scale-free single-pair threshold exists — near-intersecting hypotheses are rejected
  downstream by whole-map G(2,4) scoring. In SE(3) intersecting pairs are fine; the scale DOF makes them degenerate.
- **Results:** none final yet — rank v113 against v102 on the three cells (baselines/eval_matchers_real.py, 11 paired
  seeds, same session) before any number goes in.

## Decisions in force (2026-09-10)

- Scope: cross-modal MAP registration in general; lines = the chosen
  representation, motivated in the intro. **TITLE (Ruey 2026-09-13):
  "Scale-Aware Cross-Modal Map Registration via Structured Geometric
  Features"** — registration is the head noun, lines are not named, the
  scale differentiator stays in the title. No acronym/system name (SCALAR
  rejected 09-04; also a double-anonymity risk via the public project page).
  Double-anonymous; 8 pages incl. refs; deadline Sept 15 PST.
- **RESULTS READY (Ruey 2026-09-13): checkpoint = v74 ONLY (all others
  retired); experiments DONE. RUNTIME CONFIRMED FINAL (Ruey 2026-09-15) —
  the runtime table below renders as plain numbers, no \pend.**
  §VI content lives in this file's §VI notes; pull numbers from there, never
  from session memory; do not rerun experiments before writing.
- §V (data) is now determined by v74: generator = SIMPLE (4 evidence-chosen
  primitive pools) + SOUND rotation mixture + LOCAL submap axis, dataset
  `synthetic_simple1`, fully synthetic, zero-shot framing as planned.
  **§V MOTIVATION ORDER (extended per Ruey 2026-09-15):** open with WHY
  synthetic at all — (a0) real SLAM MAP data is hard to collect (a single
  training pair needs paired cross-modal captures of the same environment
  plus a full SLAM run per map; usable cross-modal pairs number in the
  tens-to-hundreds, not the hundreds of thousands training needs) **and
  models trained on it do not generalize** (measured: fine-tuning on real
  KITTI sequences improved those sequences 5-9x yet did not transfer to
  held-out ones — the v23 finding); (a) even where maps exist, GT
  correspondence LABELS are unobtainable at quality (GT Sim(3) itself
  estimated; gates mislabel; ~8° cross-modal noise floor); (b) lines make
  synthesis sufficient — pure geometry, the domain gap reduces to
  measurable statistics, no renderer [Mayer, FlowNet, DA-V2,
  PC-FractalDB]; (c) hence zero-shot: real data only for calibration and
  checkpoint selection.
- Method = **the code as it stands**: `solve_sim3` with alt_iters=3, 2-sign
  proposal. Parameters per-cell FINAL (see recon note 7 + §VI notes);
  alt 3/5/10 measured identical on ScanNet++ (scale-is-failures memory).
- Benchmarks: **ScanNet++ mono→LiDAR 810 pairs (~100 scenes)**, KITTI full
  (8 pairs; Tables 1+2), KITTI submaps ONLY as rotated Table 2 (57
  instances, LIMITATION framing). 7-Scenes and NCLT dropped (NCLT →
  framed inline limitation).
- ICP-basin/global-search: one clause in IV-B (recon note 6), quantified in
  §VI (superseded 2026-09-10: NOT an intro paragraph).

## Reconciliation notes for the canonical text below (apply at generation)

1. Method (iii): the sentence "1,2,3 and 5 iterations give identical results
   on all four benchmarks... \pend{We run a single iteration}" —
   **REPLACE**: code runs THREE iterations; the saturation measurement was on
   the superseded benchmark set. Say: converges linearly and saturates within
   a few iterations; we run three. Drop the \pend + TODO comment.
2. Parameters paragraph: keep K=200/n_s=2000 etc. (the code); DELETE the
   TODO about K 600–1200 (that was v54-tuning, checkpoint-dependent →
   experiments). The "~60 ms" timing was measured on 7-Scenes — re-measure on
   the new cells or mark \pend at generation.
3. Method (iii) "measure its bias in \cref{sec:experiments}" and selection
   "measured in \cref{sec:experiments}" — fine, those measurements exist and
   go into §VI later.
4. Prelim/method reference \cref{sec:intro} and \cref{sec:data} — intro will
   exist; sec:data will be a stub section with the label present.
5. 47% sign-flip figure: measured on 7-Scenes GT corr. Either re-measure on
   ScanNet++ or phrase "in our cross-modal data" (as is — acceptable).
6. IV-B opening thesis paragraph: add one brief clause on GLOBAL search
   (per Ruey 2026-09-10, moved out of the intro) — e.g. "The estimator is a
   single-pass hypothesize-and-score procedure; it requires no
   initialization, which cross-modal map pairs cannot supply." Keep it to a
   clause; the quantified ICP-basin evidence goes to experiments.
7. **SUPERSEDED (Ruey 2026-09-16): NO Parameters paragraph in §IV at
   all** — the Method section carries no tuning values and no computer
   setup. The canonical "Parameters" paragraph (K=200/n_s=2000/τ=2.5°/
   ~60 ms) is DROPPED from §IV entirely. The per-cell tuned configs
   (ScanNet++ K=400/τ=6°/skew=0.05/n_s=8000/alt=3; KITTI full K=600/τ=9°/
   skew=0.3/n_s=2000; submaps = the ScanNet++ config; 11 seeds) are
   stated ONLY in §VI-A alongside the per-cell tuning rule for all
   methods; hardware and runtime numbers appear ONLY in §VI-E. The only
   parameter remark that may stay in §IV is the design statement already
   in the normalization subsubsection: all solver thresholds are
   calibrated in α-normalized units.
8. **The "deliberately modest n_s / larger budgets increase impostor
   exposure" sentence in position-aware selection NEEDS SOFTENING.** That
   less-is-more finding came from the old 7-Scenes-era benchmarks; on the
   expanded ScanNet++ cell n_s=8000 beats 2000 significantly (356 vs 338
   rot<5, p=0.009 at 11 seeds). Either drop the budget clause from the
   false-consensus argument or scope it precisely to what experiments show.
   The alt-iters re-test on ScanNet++ crashed (harness sort bug) — no new
   alternation data; alt=3 stands.
9. **IV-B RESTRUCTURE (Ruey 2026-09-14): false consensus DEMOTED to a closing
   mention; the alternating closed-form Grassmannian solver PROMOTED.**
   (a) The IV-B thesis paragraph must NOT lead with "consensus returns a
   confidently wrong pose" — open instead on the estimator's own merits:
   single-pass propose-and-verify, no initialization (which cross-modal
   pairs cannot supply), closed-form throughout.
   (b) The alternation gets its OWN subsubsection, promoted out of
   "hypothesis generation stage (iii)": e.g. "Closed-form alternating
   refinement on the affine Grassmannian" — Eqs. alt_cost + latent_update,
   the lift-not-reprojection γ interpretation, monotone descent, exact GT
   fixed point, sign-invariance/flip-family remark. The consistency filter
   follows it naturally (it consumes the converged cost).
   (c) FALSE CONSENSUS = the END of the selection subsection only: after the
   criterion's properties, 1-2 closing sentences — position-awareness is
   what defeats the false-consensus failure of correspondence-level
   consensus on repetitive structure [Group-k, QDEGSAC inline], quantified
   in §VI. No lead paragraph, no subsection of its own.
   (d) Intro contribution (b) wording should name the solver accordingly:
   "a prior-free, initialization-free Sim(3) estimator built on a
   closed-form alternating solver on the affine Grassmannian with
   position-aware whole-map scoring."
10. **CODE AUDIT of §IV (2026-09-14, lib verified unchanged since the
    canonical text; v74 checkpoint config read directly).** VERIFIED ✓:
    input whitening (query-moment std, both clouds, canon-free
    matcher_input); equivariant-origin Eq.; two-lift split (σ-normalized
    graph k=10 / raw scale-carrying features); 20-D edge → conv32 →
    mean-pool → MLP-128; 12 alternating self/cross layers, 4 heads;
    Sinkhorn μ=0.1, 30 iters, learned marginals; loss = balanced BCE +
    0.2·matchability (v74 config: match_w 0.2, net_lambda 0.1,
    net_maxiter 30); solver α-norm, top-K, skew gate (both clouds, median
    foot radius), (t,s) system sign convention m^r = sRm^q − [Rd^q]×t,
    alternation Eqs. 8–9 line-by-line, cost filter, G(2,4) count over all
    K with θ₂-vs-τ via cos compare. The scoring embeds lines via m×d
    rather than the foot d×m — checked: equivalent under the orthogonal
    map diag(−I,1) of R⁴, so "principal angle between the embeddings" is
    EXACT as written; no text change needed.
    THREE ADJUSTMENTS at generation:
    (a) minimal-solve sentence: the code also per-line sign-canonicalizes
        the REFERENCE directions for the initialization — add the clause
        "(reference lines are likewise sign-canonicalized for the
        initialization; the refinement itself is sign-invariant)".
    (b) "There is no refinement stage" → scope it: "no refinement stage
        within the estimator" — §VI carries the separate, explicitly
        labeled (t,s) post-refinement row and the wording must not collide.
    (c) benchmark-facts for the no-init clause + §V/§VI (from
        launch_v74_simple.sh coverage check): the EXPANDED ScanNet++ cell
        has median relative rotation ~135° (a mono map's frame is fixed by
        its initialization; 209 scenes sample the whole range) — this is
        the measured justification for "no initialization, which
        cross-modal map pairs cannot supply", and why rotation medians
        read ~7° now vs ~4° on the old 29-scene set (harder pairs, not a
        regression). Benchmark overlap median (11.9%) sits at training's
        p5 — the real cells live in the left tail of what v74 saw
        (honest §V sentence). §V generator facts confirmed: v74 =
        synthetic_simple1 with FOUND+INDOOR+MONO+DEALIAS+SOUND+LOCAL
        (LOCAL_P 0.12) + SIMPLE (10 pools → 4, signature-measured
        near-duplicates removed; regimes untouched; SIMPLE=0 bit-exact).

## CANONICAL TEXT — Preliminaries (Ruey-formalized 2026-09-04, restore verbatim)

```latex
\section{Preliminaries and Problem Formulation}
\label{sec:prelim}

\subsection{Pl\"ucker Lines and the Action of $\Simthree$}
\label{sec:prelim_plucker}

An infinite 3D line is written in Pl\"ucker coordinates
$L = [\bfm; \bfd] \in \R^6$, where $\bfd \in \R^3$ is a unit direction and
$\bfm = \bfp \times \bfd$ is the moment, computed from any point $\bfp$ on the
line. The two constraints $\norm{\bfd} = 1$ and $\bfm^\top \bfd = 0$ leave the
expected four degrees of freedom. The point of the line closest to the origin is recovered as $\bfp_0 = \bfd \times \bfm$.

A similarity transform $T = (s, \bfR, \bft) \in \Simthree$, acting on points as
$\bfx \mapsto s\bfR\bfx + \bft$ with scale $s > 0$, rotation
$\bfR \in \SOthree$, and translation $\bft \in \R^3$, acts on Pl\"ucker lines
as
\begin{equation}
  \bfd' = \bfR\bfd, \qquad
  \bfm' = s\bfR\bfm + \bft \times (\bfR\bfd).
  \label{eq:sim3_action}
\end{equation}
Note that the scale multiplies only the moment: direction is scale-blind, and
any estimator that reasons about scale must therefore engage the position
information carried by $\bfm$.

\emph{Sign ambiguity.} Pl\"ucker coordinates are homogeneous in sign:
$[\bfm; \bfd]$ and $[-\bfm; -\bfd]$ denote the same line, and line detectors
assign the sign arbitrarily. Any quantity derived from a line must either be
invariant to this flip or handle it explicitly.

\subsection{The Affine Grassmannian $\Graff(1,3)$}
\label{sec:prelim_graff}

The space of lines in $\R^3$ is the affine Grassmannian $\Graff(1,3)$. Its standard embedding
\cite{lusk2022graffmatch} lifts each affine line to a \emph{linear} 2-plane in
$\R^4$ through homogeneous coordinates: the line
$\{\bfp_0 + \alpha\bfd \mid \alpha \in \R\}$ maps to
\begin{equation}
  \mathrm{span}\!\left\{
    \begin{bmatrix}\bfp_0\\ 1\end{bmatrix},
    \begin{bmatrix}\bfd\\ 0\end{bmatrix}
  \right\} \;\in\; \Gr(2,4).
  \label{eq:graff_lift}
\end{equation}
Let $\bfY \in \R^{4\times 2}$ be an orthonormal basis of this plane, obtained
by normalizing $[\bfp_0; 1]$ and Gram--Schmidt-orthogonalizing $[\bfd; 0]$
against it. The orthogonal projector
\begin{equation}
  \bfP = \bfY\bfY^\top \in \R^{4\times 4}
  \label{eq:projector}
\end{equation}
is independent of the choice of basis, and in particular invariant to
the Pl\"ucker sign flip: negating $[\bfm;\bfd]$ leaves $\bfp_0$ untouched and
only negates the second basis vector, which spans the same subspace. The
representation removes the sign ambiguity of \cref{sec:prelim_plucker} by
construction.

\emph{Principal angles and the chordal metric.} For two lines with bases
$\bfY_i, \bfY_j$, the singular values of $\bfY_i^\top\bfY_j \in \R^{2\times2}$
are the cosines of the two principal angles
$\theta_1 \le \theta_2$ between the planes. These angles are the complete
relative invariants of the pair: for two lines they encode exactly the
inter-line angle and the (normalized) inter-line distance. The chordal
distance
\begin{equation}
  \norm{\bfP_i - \bfP_j}_F^2
  = 2\left(\sin^2\theta_1 + \sin^2\theta_2\right)
  \label{eq:chordal}
\end{equation}
is Euclidean-embeddable: stacking the 10 unique entries of the symmetric
$\bfP$ (off-diagonal entries scaled by $\sqrt{2}$) gives a vector
$\vecP \in \R^{10}$ whose Euclidean distance equals \cref{eq:chordal}. Any computation expressed in Euclidean terms can therefore operate directly on $\vecP$.

The lift \cref{eq:graff_lift} appends a dimensionless $1$ to a position $\bfp_0$ carrying units of length, so expressing the positions in some normalized unit before homogenization is unavoidable. This is dimensional analysis rather than a design choice, and every use of the embedding in this paper states which normalization it uses.

\subsection{Problem Formulation}
\label{sec:prelim_problem}

Two maps of the same environment are built by different sensor pipelines: a \emph{reference} map reconstructed in metric units (e.g.\ depth cameras or LiDAR) and a \emph{query} map reconstructed up to an unknown global scale (e.g.\ monocular RGB). The goal is the similarity transform
$(s, \bfR, \bft) \in \Simthree$ that maps the query into the reference frame.
Following the representation choice of \cref{sec:intro}, each map is reduced
by its modality-native front-end to a line map, yielding reference
$\mathcal{L}^r = \{L^r_i\}_{i=1}^{N_r}$ and query $\mathcal{L}^q = \{L^q_j\}_{j=1}^{N_q}$, so registration proceeds from line geometry alone, with no appearance information crossing the modality boundary. The cross-modal setting is what makes this hard: the two maps overlap only partially, detect systematically different subsets of the environment's lines, and carry modality-specific fragmentation and noise.
```

## CANONICAL TEXT — Method (Ruey-formalized 2026-09-04; apply reconciliation notes 1–2)

```latex
\section{Method}
\label{sec:method}

Our pipeline has two components: a learned line matcher (\matcher{}, \cref{sec:method_matcher}) that produces a soft correspondence matrix between the two maps, and a line-based $\Simthree$ estimator (\cref{sec:method_solver}) that recovers $(s,\bfR,\bft)$ from it. Both are built on the single geometric primitive of \cref{sec:prelim_graff}: the matcher encodes each line by its affine-Grassmann neighborhood, and the estimator scores candidate poses by affine-Grassmann principal angles. % forward-ref the pipeline/teaser figure here.

\subsection{Line Matching: \matcher}
\label{sec:method_matcher}

\subsubsection{Input normalization}
Both maps are first expressed in a shared unit by dividing all moments by the
standard deviation of the query moments. This single normalization makes the matcher invariant to the arbitrary choice of world units --- scaling both maps by any common factor leaves its input unchanged --- while preserving the query-to-reference scale ratio. No sign handling is applied: the encoder below is sign-invariant by construction (\cref{sec:prelim_graff}). In our cross-modal data $47\%$ of true correspondences carry opposite Pl\"ucker signs, and prior line matchers must spend augmentation or a symmetrized embedding on the flip; here the representation absorbs it.

\subsubsection{Equivariant centering}
To reduce the search space for downstream alignment, we factor out translation by centering each cloud at its intrinsic origin $\bfc$ — the unique point minimizing the total squared distance to all lines:
\begin{equation}
  \bfc = \bfA^{-1}\bfb,\quad
  \bfA = \sum_i (\bfI - \bfd_i\bfd_i^\top),\quad
  \bfb = \sum_i (\bfI - \bfd_i\bfd_i^\top)\,\bfp_{0,i},
  \label{eq:equiv_origin}
\end{equation}
which transforms exactly as $\bfc \mapsto s\bfR\bfc + \bft$. The
perpendicular offset of each line, $\bfq_i = (\bfI - \bfd_i\bfd_i^\top)(\bfp_{0,i} - \bfc)$, then transforms as $\bfq_i \mapsto s\bfR\,\bfq_i$ --- a pure rotation-plus-scale that downstream
stages can reason about cleanly.

\subsubsection{Grassmannian graph encoder}
Each line is lifted via \cref{eq:graff_lift} using its centered offset
$\bfq_i$, yielding the $10$-dimensional embedding $\vecP_i$. Two versions of
the lift serve two different roles:
\begin{itemize}
  \item \textbf{Graph}: offsets are additionally divided by the per-cloud scale $\sigma = \mathrm{median}_i\norm{\bfq_i}$ before lifting, and each line's $k{=}10$ nearest neighbors are found by Euclidean distance on $\vecP$, which by \cref{eq:chordal} is exactly the chordal Grassmann distance. Scale-normalizing prior to $k$-NN search yields scale-consistent neighborhoods, encouraging the graph to construct similar local topology in both clouds despite scale differences.
  \item \textbf{Node features} (scale-carrying): the lift is applied
  without the $\sigma$ division. A per-cloud scale statistic assumes
  the two maps cover comparable content, an assumption partial overlap
  violates (we measure its bias in \cref{sec:experiments}); we instead let the
  network see raw scale and learn to handle it from training coverage
  (\cref{sec:data}).
\end{itemize}
For every directed edge $(i,j)$ of the graph, the feature
$\bm{e}_{ij} = [\vecP_j - \vecP_i;\, \vecP_i] \in \R^{20}$ is processed by a
shared linear layer (width 32), mean-pooled over the $k$ neighbors, and lifted
by an MLP to a $128$-dimensional node descriptor. We add no hand-crafted
relative channels: the principal angles of an edge are already determined by
its endpoint embeddings ($\langle \vecP_i, \vecP_j\rangle = \cos^2\theta_1 + \cos^2\theta_2$), and adding them explicitly changes nothing measurably.

\subsubsection{Attentional refinement and matching}
Following PlückerNet~\cite{liu2021plueckernet} and SuperGlue~\cite{sarlin2020superglue}, node descriptors are refined using alternating self- and cross-attention. Two heads predict per-line matchability distributions $\bm{r}$ and $\bm{c}$, which serve as the learned marginals of an entropic optimal transport problem. Solving this via Sinkhorn iterations~\cite{cuturi2013sinkhorn} yields a soft correspondence matrix $\bfP_{\mathrm{corr}} \in \R^{N_r \times N_q}$; the marginals prevent matchless lines from corrupting the transport assignment. The network is trained on synthetic data (\cref{sec:data}) using a combined correspondence and matchability loss.

\subsection{Line-Based $\Simthree$ Estimation}
\label{sec:method_solver}

The estimator is a single-pass hypothesize-and-score procedure. Its design is
driven by one observation, developed in \cref{sec:g24_selection}: on
repetitive structure, classical consensus maximization returns a
\emph{confidently wrong} pose, so the scoring criterion --- not the minimal
solver --- is where robustness must live.

\subsubsection{Normalization}
Both maps are scaled by $\alpha = 1/\mathrm{median}_i\norm{\bfp^r_{0,i} -
\tilde{\bfp}^r_0}$ (the reference median foot radius, $\tilde{\bfp}^r_0$ the
median foot point), placing the \emph{reference} at unit scale. All solver
thresholds are calibrated in these units; the returned $\bft$ is mapped back
to metric units by $1/\alpha$. This is the estimator's only normalization and
its only use of a scene statistic.

\subsubsection{Hypothesis generation}
From the top $K$ entries of $\bfP_{\mathrm{corr}}$ we draw $n_s$ random
2-line minimal samples. Each sample passes four stages:

\emph{(i) Skew observability gate.} Two lines determine a similarity only if
they are skew: a near-coplanar pair is scale-degenerate (scale trades against
translation about the meeting point) while remaining perfectly
self-consistent, so no residual test downstream can reject it. We require
\begin{equation}
  \bigl|(\bfd_1 \times \bfd_2)^\top(\bfp_{0,2} - \bfp_{0,1})\bigr|
  \;>\; \epsilon_{\mathrm{skew}}\,\sigma
  \label{eq:skew_gate}
\end{equation}
in both clouds ($\sigma$ the per-cloud median foot radius, making the gate
scale-free). Rejected samples are never solved.

\emph{(ii) Closed-form minimal solve, both signs.} The Pl\"ucker sign is
unknown per line, and with only two correspondences it is not reliably
decidable: we canonicalize the first query line and propose \emph{both} signs
of the second (two hypotheses per sample), leaving the decision to the global
scoring stage. For each sign combination, $\bfR$ is the SVD-Procrustes fit of
the two direction pairs, and $(\bft, s)$ follow from the moment constraint of
\cref{eq:sim3_action}, which is linear in both:
\begin{equation}
  \bfm^r_i \;=\; s\,\bfR\bfm^q_i \;-\; \crossmat{\bfR\bfd^q_i}\,\bft,
  \qquad i = 1,2,
  \label{eq:ts_solve}
\end{equation}
six equations in four unknowns, solved in closed form.

\emph{(iii) Alternating latent refinement.} The minimal solve fits directions
and moments separately; we then polish it on the criterion the selection stage
actually uses, the affine-Grassmann projection distance. Write the reference
line's lift \cref{eq:graff_lift} in the unit-norm form
$[\bfy_i;\,\eta_i]$ with $\eta_i = (1 + \|\bfp^r_{0,i}\|^2)^{-1/2}$ and
$\bfy_i = \eta_i\,\bfp^r_{0,i}$, and let
$\bfu_i = \bfR\bfd^q_i$, $\bfz_i = s\bfR\bfp^q_{0,i} + \bft$ be the transformed
query direction and foot. The cost
\begin{equation}
  C = \sum_i \underbrace{1 - (\bfu_i^\top\bfd^r_i)^2}_{\text{direction}}
    + \underbrace{\|\bfy_i^\perp - \gamma_i\bfz_i^\perp\|^2
                  + (\eta_i - \gamma_i)^2}_{\text{affine}}
  \label{eq:alt_cost}
\end{equation}
($\cdot^\perp$ the component orthogonal to $\bfu_i$) is minimized by
alternating two blocks, each solved in closed form.

The first block is the \emph{latent update}: the affine-Grassmann distance is
defined by a minimization over \emph{where on each line} the closest
representatives lie, and with $(s,\bfR,\bft)$ held fixed those latent
coordinates admit an exact solution,
\begin{equation}
  \gamma_i = \frac{\bfz_i^{\perp\top}\bfy_i^\perp + \eta_i}
                  {\|\bfz_i^\perp\|^2 + 1},\quad
  \lambda_i = \frac{\bfu_i^\top\bfd^r_i}{s},\quad
  \alpha_i = \frac{\bfu_i^\top(\bfy_i - \gamma_i\bfz_i)}{s},
  \label{eq:latent_update}
\end{equation}
which lift back to query-frame points
$\bfx^{\mathrm{dir}}_i = \lambda_i\bfd^q_i$ and
$\bfx^{\mathrm{aff}}_i = \alpha_i\bfd^q_i + \gamma_i\bfp^q_{0,i}$. Here
$\gamma_i$ is the homogeneous weight of line $i$: it says how much of the
line's representative is position rather than direction, and it is what makes
the update a \emph{lift} rather than a reprojection --- the latents are free
coordinates on the subspace, not residuals.

The second block holds the latents fixed, which reduces \cref{eq:alt_cost} to
a weighted similarity Procrustes problem in $(s,\bfR,\bft)$ --- with the
translation entering weighted by $\gamma_i$, so the centroids are
$\gamma$-weighted --- solved by one SVD in the standard way. Each block is an
exact minimizer of the same cost, so the iteration descends monotonically, and
the ground-truth transform is an exact fixed point (verified numerically to
$10^{-15}$).

The objective is sign-invariant by construction (foot points and projectors,
never raw Pl\"ucker coordinates), yet the $180^\circ$ flip family are
\emph{local minima} of \cref{eq:alt_cost} --- the descent cannot rescue a
wrong-sign initialization, which is why the sign decision is deferred to the
global scoring stage. Convergence is linear and saturates within a few
iterations; we run three. The stage's value is its principled sign-invariant
cost, which the filter below consumes.
% ^ reconciliation note 1 applied: describes the code (alt_iters=3).

\emph{(iv) Consistency filter.} A 2-line correspondence imposes eight
constraints on seven degrees of freedom, so a contaminated pair cannot fit
its own minimal problem: hypotheses whose converged projection cost exceeds
$c_{\max}$ are discarded. The filter does not change accuracy at any tested
threshold; it exists to halve the cost of the scoring stage.

\subsubsection{Position-aware selection}
\label{sec:g24_selection}
Every surviving hypothesis $(s,\bfR,\bft)$ is scored against \emph{all} $K$
candidate correspondences: the query line of each pair is transformed by the
hypothesis, both lines are lifted to $\Graff(1,3)$
(\cref{sec:prelim_graff}, in the $\alpha$-normalized units), and the pair is
an inlier if the largest principal angle between their 2-planes is below a
single threshold $\tau$:
\begin{equation}
  \mathrm{score}(s,\bfR,\bft) \;=\;
  \sum_{(i,j) \in \mathrm{top}\text{-}K}
  \mathbf{1}\!\left[\theta_2\bigl(T(L^q_j),\, L^r_i\bigr) < \tau\right].
  \label{eq:g24_score}
\end{equation}
The highest-scoring hypothesis is returned. There is no refinement stage: the
residual error of the winning hypothesis is bounded by the correspondence
noise itself, and every refinement variant we tested (robust manifold ascent,
moment least squares, alternation restarts) tied or lost
(\cref{sec:experiments}).

The choice of criterion is the point, because consensus over
correspondence-level residuals fails here in a specific way. On repetitive
structure --- stair treads, window grids, repeated facades --- a wrong pose
that maps the query onto a shifted copy of the same structure gathers genuine
agreement: many false correspondences, individually plausible and mutually
consistent, outvote the truth, and enlarging the sample budget makes the
impostor \emph{more} likely to be found, not less (hence the deliberately
modest $n_s$; measured in \cref{sec:experiments}). The principal angle
$\theta_2$ defeats this by engaging \emph{position}: such an impostor aligns
directions perfectly but displaces positions, and \cref{eq:g24_score}
rejects it --- whereas direction residuals are blind to it and moment
residuals are lever-arm-amplified and scale-blind. The criterion is also
sign-invariant, cannot reward a collapsed scale ($s \to 0$ places no line
near its reference, so no scale prior or clamp is needed), and carries a
single parameter $\tau$ shared across scenes.

\subsubsection{Parameters}
One configuration is used everywhere:
$K{=}200$, $n_s{=}2000$, $\epsilon_{\mathrm{skew}}{=}0.05$,
$c_{\max}{=}0.12$, three alternation iterations, and
$\tau = 2.5^\circ$ indoors / $3^\circ$ outdoors (with $n_s{=}4000$ outdoors).
The full estimator runs in \pend{$\sim 60$}\,ms per map pair on a single CPU
core. % timing was measured on the superseded benchmark; re-measure.
```

## Macros (generation-time preamble)

```latex
% \blank = red missing-data marker; \pend{x} = orange provisional number;
% \todo{x} = blue note. \matcher = ScalePluckerNet.
% Math: \R \bfm \bfd \bft \bfp \bfq \bfc \bfx \bfb \bfY \bfP \bfA \bfI \bfR
% \bfM \bfz (bm bold); \Simthree \SEthree \SOthree \Graff \Gr \vecP
% \crossmat{v} = [v]_x; \norm{}. Class: ieeeconf (letterpaper,10pt,conference),
% \overrideIEEEmargins; packages amsmath amssymb amsfonts bm graphicx booktabs
% multirow cleveref xcolor. ieeeconf.cls must be uploaded (not in TeX Live);
% a verified copy was fetched from PaperPlaza on 2026-09-04 (re-fetch:
% https://ras.papercept.net/conferences/support/files/ieeeconf.cls).
```

## §II Related Work — division REVISED by Ruey 2026-09-10 + solving ¶ added 2026-09-14: FIVE bold-lead paragraphs

(Supersedes the earlier version that had a standalone "robust estimation and
false consensus" paragraph — Ruey: false consensus is NOT mentioned in related
work at all; estimation literature is tied into the Sim(3) paragraph.)

1. **Cross-modal registration.** I2P (FreeReg, 2D3D-MATR — scale from the
   metric cloud); camera-in-LiDAR-map (CMRNet→LHMap-loc; Yu IROS'20 lines);
   map-to-map (VLMA — never matches cross-modally); cross-source PCR
   (Cross3DReg — SE(3) after normalizing scale away); splat/NeRF registration
   touching scale (GaussReg, PhotoReg, SIREN — appearance/semantics-mediated).
   LANDING: nobody estimates Sim(3) between two maps from geometry alone
   across modalities; SOTA sidesteps cross-modal correspondence.
2. **Sim(3) in SLAM and map merging.** Strasdat RSS'10 (Sim(3) enters SLAM:
   mono scale drift) → ORB-SLAM3 Atlas (covisibility-gated Sim(3) merge;
   unavailable cross-modally) → collaborative SLAM one-liner. LANDING:
   Sim(3) is established for trajectories within mono SLAM; every merge
   mechanism needs image-level covisibility — structurally unavailable
   across modalities.
3. **3D line matching.** Bartoli & Sturm 2004 (alignment of line
   reconstructions, the classical ancestor). Then THE CONTRAST Ruey wants:
   **GraffMatch showed the affine Grassmannian provides ROBUST line matching
   — but as pairwise invariants inside combinatorial consensus (CLIPPER
   max-clique), which is SLOW and doesn't scale; PlueckerNet is learned and
   runs ONLINE — but its architecture DECOUPLES directions and moments into
   separate branches/graphs, discarding the coupled geometry, and it is
   SE(3)-only.** LANDING: we take GraffMatch's representation and
   PlueckerNet's speed — a unified Grassmannian embedding as the substrate
   of a learned, online descriptor, under Sim(3).
4. **Pose solving (NEW ¶ per Ruey 2026-09-14 — brief walkthrough of the
   current solving literature, placed AFTER matching).** Closed-form
   similarity from point correspondences (Umeyama) → robust/certifiable
   estimation with scale (TEASER++: decoupled invariants, scale by adaptive
   voting) → consensus/clique hypothesis selection (MAC one-liner) → global
   optimization is SE(3)-bound (Go-ICP; Sim(3) BnB barely exists) → local
   solvers (ICP family) need an initialization cross-modal pairs lack →
   line-specific solving: Bartoli's line-motion alignment;
   **Shin ICCV'25 — iterative geodesic optimization of an affine-Grassmann
   cost, SE(3)-only (moved here from the matching ¶; the direct solver
   contrast)**. LANDING: existing solvers are point-centric, SE(3)-bound,
   or iterative on the manifold — a line-based Sim(3) solver with
   closed-form stages is missing; ours provides one (sets up the promoted
   IV-B alternation).
5. **Line-based SLAM as the map source.** We register maps produced by line
   SLAM: the mono line-SLAM systems we surveyed/built (PL-SLAM,
   Structure-PLP-SLAM; UL-SLAM incomplete; AirSLAM point-line, 2025) all
   produce line maps — and every MONOCULAR one is reconstructed only up to
   scale, so none of their maps can be registered to a metric reference by
   any SE(3) method; visual-inertial variants (PL-VINS) resolve scale only
   by adding a sensor. LIMAP for offline multi-view line mapping. LANDING:
   line maps are abundant and mono line maps are structurally Sim(3) objects
   — the registration tool for them is missing, which is this paper.

NOTES: synthetic/zero-shot lit (Mayer, FlowNet, DA-V2, PC-FractalDB, Xu) goes
in §V's opening, NOT here. False-consensus support cites (Group-k IJRR'24,
QDEGSAC) appear ONLY inline in §IV-B's selection paragraph where the argument
is made — no related-work coverage. 2D line matchers (GlueStick) optional
one-liner in ¶3 if space (appearance can't cross modalities).

## §I Intro — plan (REVISED by Ruey 2026-09-10: no global-search paragraph)

- ¶1 general problem: maps from different sensors must share a frame
  (multi-robot, multi-session, AR); two structural obstacles: appearance gap
  (descriptors don't transfer) + scale gap (mono up-to-scale ⇒ Sim(3);
  SE(3) methods structurally inapplicable). Cite Strasdat for Sim(3)-in-SLAM;
  gap sentence per §II ¶1 landing.
- ¶1b THE METRIC-DEPTH REBUTTAL (Ruey 2026-09-13; SOURCING REVISED
  2026-09-15): recent metric monocular depth foundation models (Depth
  Anything V2/DA3) suggest an apparent escape — lift the mono map to metric
  and solve in Euclidean space under SE(3). Two reasons it does not
  dissolve the problem: (a) COMPUTE — a depth foundation model over every
  keyframe of a map is heavy next to geometry-only registration; (b) it is
  only APPROXIMATELY metric — **cite THEIR OWN reported metric accuracy
  (pull the AbsRel / scale-error figures from the Depth Anything V2/DA3
  paper at generation; verify numbers against the actual paper)** — so the
  problem cannot simply be solved in Euclidean space: the residual scale
  error still demands a robust Sim(3) solver. Our internal 2.27x
  measurement is DROPPED from the paper (their own numbers make the point).
  1-2 sentences; NOT a baseline row.
- ¶2 representation choice: shared geometric currency → lines (every
  modality produces them; compact N×6; same physical structure observable by
  all sensors; FGPL as external support for geometry-only).
- ¶3-NEW OUR-WORK OVERVIEW (Ruey 2026-09-15: brief intro of the work
  BEFORE the contributions — the ICRA "In this paper we present..." ¶):
  3-5 sentences walking the pipeline once at altitude: we register maps
  from different sensors by reducing each to a 3D line map with its
  modality-native front-end; a learned matcher embeds every line on the
  affine Grassmannian — a representation that removes the Plücker sign
  ambiguity and the choice of units by construction — and is trained
  entirely on procedurally generated synthetic pairs; a closed-form
  Sim(3) estimator then proposes poses from two-line samples, refines
  them by closed-form alternation on the same manifold, and selects by a
  position-aware whole-map criterion. Zero-shot, no initialization, no
  scene priors; evaluated on 810 indoor pairs and outdoor KITTI.
- ¶4 contributions (wording of (a) pending checkpoint decision):
  (a) \matcher: sign-/unit-/translation-invariant-by-construction
  Grassmannian line matcher trained fully synthetically; (b) prior-free,
  initialization-free Sim(3) estimator with position-aware G(2,4) whole-map
  scoring; (c) **the benchmark, grounded in the front-end survey**: we
  tested the available line-SLAM front-ends across monocular and LiDAR
  modalities and propose the benchmark built from the pairing that captures
  the most closely corresponding line features across modalities
  (cross-modal correspondence yield — not trajectory error — as the
  selection criterion): ScanNet++ mono→LiDAR, KITTI mono→LiDAR full +
  submaps.
- The GLOBAL-SEARCH point is NOT an intro paragraph (Ruey): mention briefly
  in §IV (one clause in IV-B's opening: single-pass, no initialization —
  cross-modal map pairs offer none) and put the quantified ICP-basin
  material in experiments if needed.
- fig:teaser here (see "Figures — FINAL plan" below).

## Figures — FINAL plan (Ruey 2026-09-10): 3 pictures + 2 diagrams

Pictures (qualitative):
1. `fig:teaser` (§I) — INFORMAL qualitative comparison; sells the problem at
   a glance (e.g. mono line map vs LiDAR line map before/after registration).
2. `fig:qual_scannetpp` (§VI) — ScanNet++ mono→LiDAR qualitative result.
3. `fig:qual_kitti_submap` (§VI) — KITTI SUBMAP qualitative only; the full
   map is NOT shown again (submap is the harder, more informative view).

Diagrams:
4. `fig:pipeline` (§IV opening) — the full system: two line maps →
   normalization → \matcher → P_corr → solve_sim3 stages → (s,R,t).
5. `fig:scaleplucker` (§IV-A) — the ScalePluckerNet architecture: raw [m;d] →
   equivariant centering → Grassmannian lift (invariant graph / scale-carrying
   vec(P) features) → 20-D edge conv → 12× self/cross attention +
   matchability heads → Sinkhorn → P_corr.

## RAP / Register Any Point — placement (Ruey 2026-09-12: "very related,
## potential future extension"; full analysis in memory reference-rap-register-any-point)

- **§II ¶2** (Sim(3)+estimation paragraph), one sentence: even the current
  SOTA in zero-shot multi-view point registration (RAP, ECCV 2026) is
  SE(3)-only, and **its own roadmap lists metric scale differences as open**
  — third-party validation of the gap, cite alongside LiDAR-VGGT.
- **NOT a baseline (Ruey 2026-09-13, supersedes the earlier plan):**
  supplying RAP the scale it cannot estimate would be unfair; related-work
  + future-work placement only.
- **§VII conclusion / future work**: Our method resolves scale → RAP-style dense
  registration refines SE(3); apt because the submap weakness is
  correspondence aliasing and dense methods sidestep correspondences.

## ICRA HOUSE STYLE — rules for the one-shot (studied 2026-09-12)

Source: full-text study of 8 ICRA-accepted papers — CLIPPER (ICRA'21),
nerf2nerf ('23), Colmap-PCD ('24), PhotoReg ('25), KISS-Matcher ('25),
MAC-VO ('25 BEST PAPER), NGEL-SLAM ('24 Best Paper Robot Vision), HeLiOS
('25). Where the two eras disagreed, the resolution is stated.

**⚠ OVERRIDE on anonymity: ICRA 2027 is DOUBLE-anonymous (verified CFP),
unlike the 2021-25 papers studied.** So: no self-citation in first person,
own prior work in third person, code sentence phrased "code will be
released" or an anonymized link — the studied papers' open self-reference
habit must NOT be imitated.

Abstract:
- Arc is fixed (8/8): context → gap ("However...") → "This paper presents
  X" → 2-3 mechanism sentences each tied to ONE claimed property →
  results sentence → CODE SENTENCE LAST (8/8 papers end on the repo/page).
- Numbers: recent papers word their claims and put numbers in Fig.1's
  caption/intro; CLIPPER-style one quantitative sentence is fine. Use at
  most one number. 6-8 sentences.

Intro:
- 4-5 paragraphs, NO outline paragraph ("remainder of this paper..." = 0/8,
  dead convention). Ends on exactly 3 contribution bullets — noun phrases
  (CLIPPER) or NGEL's bolded-keyword bullets ("Global consistency. ...");
  each bullet may carry its evidence pointer ("ablations demonstrate...").
  Last bullet conventionally = benchmark/validation (ours: the
  survey-grounded benchmark — matches).
- Fig.1 = qualitative teaser, ideally with the headline number in its
  caption ("10x faster" NGEL) — Ruey's informal-comparison teaser fits;
  note HeLiOS's alternative (a baseline-failure-mode diagram) exists.

Related work:
- ~10% of body. Bold run-in topic paragraphs or unheaded taxonomy ¶s —
  our 4-¶ plan matches. EVERY paragraph ends at a named, specific gap
  ("relies on RGB-D, which limits..."); last sentence pivots "In contrast,
  we...". The X-vs-Y one-liner pattern ("iNeRF performs image2nerf, we
  perform nerf2nerf") is ideal for SE(3)-vs-Sim(3) and RAP positioning.
  Forward-reference your own experiment that demonstrates a named
  competitor bottleneck ("see Sec. VI-D").

Method:
- Problem Definition early (our §III-C — confirmed convention; a
  Preliminaries section between RW and Method is normal: Colmap-PCD,
  PhotoReg). Roadmap paragraph mapping subsections onto the pipeline
  figure (we have fig:pipeline).
- Numbered equations, ZERO theorem/lemma environments (0/8) — prose
  claims, matching Ruey's formalized text. Algorithm box: 2/8 older
  papers only; recent ones let the block diagram carry the pipeline —
  SKIP the box, fig:pipeline does the job.
- Every design choice justified one of 3 ways: ablation forward-ref /
  inline micro-measurement / named contrast with a prior ("differs from
  SphereFormer, which...").
- Parameters: ONE dedicated paragraph, all values + hardware + runtime.
  KISS's master-parameter pattern (everything a multiple of voxel size v)
  maps directly onto ours: all thresholds live in α-normalized units —
  say so explicitly, it reads as design coherence.

Experiments (for §VI later):
- Restate the contribution claims at the top so experiments read as a
  checklist discharge (KISS).
- Metrics defined with equations/units AND the success criterion with a
  citation for thresholds ("successful if e_R<5°, e_s<10%"). Units+arrows
  in table headers ("rot [deg] ↓").
- Tables: rows grouped by method family with group labels; best marked and
  the marking DECLARED in the caption; footnote symbols for protocol
  asymmetries — our [F]/[U] flags are exactly MAC-VO's ⋆ scale-aligned
  pattern; "Ours" row last; failures as explicit entries ("diverged"),
  never dropped — matches the count-failures protocol.
- Runtime table with named hardware, per-module ms. Paired t-tests /
  significance are RARE and a differentiator — our paired-seed protocol
  should be stated as such (KISS quotes p-values).
- NO "Limitations" section at ICRA: weaknesses framed inline — concede a
  losing cell in prose, hypothesize the cause, or show a labeled failure
  figure. NCLT (self=100%/cross=0%) = framed inline paragraph or failure
  panel, not a confessional section.
- Ablations: "w/o X" row naming, one unit per contribution, bold run-in
  headers per study.

Conclusion: 3-5 sentences past tense, restate the one headline, ≤1
future-work sentence (RAP goes there). Captions: fully self-contained
25-60 words, define colors, carry the takeaway — a figures-only skim must
deliver the whole argument. Page use: fill exactly 8 incl. refs (~50-69
refs); overflow ablation depth into an arXiv-extended appendix the paper
cites explicitly (MAC-VO pattern) — the tested-and-rejected graveyard
belongs there. Voice: "we", present-tense method, past-tense results.

## §VI FLOW PLAN (agreed structure; numbers from the content notes below)

A. **Setup** (~0.55 p, expanded per Ruey 2026-09-14: EXPLAIN EVERY BASELINE
   IMPLEMENTATION): the three cells + benchmark construction (front-end
   survey, correspondence-yield selection — discharges contribution (c));
   GT trajectory-derived with ROTATION-AWARE fitting (chordal Procrustes on
   keyframe orientations, then scale/translation from centres — 3.10→2.46°
   vs a correspondence-refit), floors QUOTED (2.46°/0.28°/1.25°); success
   gate e_R<5° ∧ e_s<10%; rotation med/<5°/<10°; 11 paired seeds,
   median-rotation aggregation; failures COUNTED (ret=returned/attempted;
   medians over returned pairs — read together); every method tuned per
   cell including ours; [F]/[U] flags declared in captions.
   **PER-BASELINE IMPLEMENTATIONS (each gets 1-2 sentences):**
   - *Bartoli+SPN* — Bartoli-Sturm line-motion Sim(3) RANSAC consuming the
     SAME cached v74 top-K correspondences as ours → isolates the SOLVER.
   - **Bartoli+PN — DROPPED AS A BASELINE (Ruey 2026-11-06: "we'll make a separate argument for why not
     PlueckerNet").** No PlueckerNet row in the baseline tables; PlueckerNet is addressed in its own paragraph/
     experiment (Semantic3D three-arm study, memory project_pluckernet_three_arms: A pretrained, B its arch +
     scale, C our matcher; plus its SE(3)-only design, no sign handling, collapse past ~90 deg). Old entry:
   - *Bartoli+PN* — same solver fed PlueckerNet-SE3 correspondences (its
     own loader: opposite [d;m] channel order, own config, CUDA-only graph
     op) → isolates the MATCHER.
   - **TEASER++ (fed) — DROPPED (Ruey 2026-11-06: "too awkward, just TEASER with its proposed FPFH features is good
     enough").** Matched-segment midpoints are not corresponding points (partial observation shifts them along the
     line), so the row measured our conversion. TEASER++ (FPFH) is the only TEASER row. Old entry:
   - *TEASER++ (fed)* — line correspondences reduced to midpoints
     (Sim(3)-covariant virtual points); TEASER++ with scale (TLS invariants,
     scale by adaptive voting); pool trimmed to top-25 because its
     max-clique over TIM ratios needs a small pure set (25→30-32 returns
     of 48 vs 1-9 at top-200; noise bound sweep does not rescue 200) —
     tuned in its favour, say so.
   - *TEASER++ (FPFH)* — standalone published pipeline on REAL point
     clouds (SLAM ORB map points vs Faro-mesh / accumulated-Velodyne
     clouds), NEVER our lines reduced to points (collinear samples
     degenerate FPFH normals); online-speed voxel settings only.
   - *6D line ICP* — correspondence-free iterative closest line in 6-D
     Plücker space with trimming; SINGLE start (identity on KITTI —
     natural, both sensors share the vehicle frame, stated; PCA-init row
     for ScanNet++). No multi-start anywhere (local minima ARE its
     limitation; 60 restarts ≈ brute-force search at ~2 min/pair).
   - *3D point ICP* — scaled point ICP on the real clouds, same
     single-start rule, ±PCA-init row.
   - *PCA init* [F] — principal axes + centroids + extent-ratio scale:
     the fair GT-free global start given to local methods.
   - **LiDAR-VGGT — DROPPED AS A BASELINE (Ruey 2026-11-06: "not really applicable here").** Its registration
     needs a shared LiDAR-inertial trajectory (pre-fusion) and a same-extent scale prior; neither exists between a
     mono SLAM map and a static scan / CAD model. No LiDAR-VGGT row in any table or figure; every number below
     that mentions it is history. It stays in related work only (its unbounded Sim(3) scale drift under FOV
     mismatch is external evidence for our scale-collapse failure mode). Old entry:
   - *LiDAR-VGGT* — SPLIT IMPLEMENTATION per cell (Ruey 2026-09-15, for
     faithfulness): **ScanNet++**: only the transplantable post-fusion
     registration term (bbox-regularized Sim(3), extent prior s0=D_r/D_q,
     [F]) on our v74 correspondences — their full pipeline requires a
     shared LIO trajectory that does not exist between a phone and a
     static scanner; state this. **KITTI**: their method followed
     FAITHFULLY — the shared-vehicle setting provides their required
     inputs, so run the two-stage pipeline: pre-fusion = per-session
     coarse Sim(3)/scale from aligning the mono SLAM's ESTIMATED keyframe
     trajectory to the LiDAR odometry trajectory (time-synced), then
     post-fusion = their bbox-regularized Sim(3) refinement. Uses
     ESTIMATED trajectories only (never GT); flag/annotate as
     trajectory-assisted rather than [F]-extent. In rotated Table 2 the
     query trajectory rotates with the map (composed identically).
   - Flag semantics: [F] extent prior ALONE lands inside the 10% scale
     gate on 45% ScanNet++ / 40% KITTI-full / 0% submap pairs — on
     full-overlap cells these methods start at the answer, and their
     submap collapse is the assumption failing (a result in itself);
     [U] oracle-init = upper bound, consumes GT.
   - Query/reference point clouds for point methods: real SLAM map points
     and real scans, submap query cropped to the quarter's bounding box so
     point and line methods see the same extent.
   **PER-CELL DIFFERENCES ¶ (Ruey 2026-09-15: after introducing the
   baselines, state explicitly what changes between ScanNet++ and KITTI —
   one compact paragraph; everything not listed is IDENTICAL across cells:
   same harness, same success gate, same 11-seed protocol, same
   correspondence caches):**
   - *ICP initialization*: KITTI = identity start — natural, both sensors
     ride the same vehicle in real time (identity is 1.28° from GT on full
     maps, 2.10° on submaps); ScanNet++ = identity is meaningless
     (handheld phone vs static scanner, pairs at 66–180°), so PCA init is
     the realistic GT-free start there. Single start in both cells.
   - *GT derivation*: both cells trajectory-derived, but differently —
     ScanNet++ via the rotation-aware fit to the capture trajectory
     (floor 2.46°); KITTI via drift-corrected alignment to the GT vehicle
     trajectory (measured 2–13 m mono warp corrected; floors 0.28°/1.25°).
   - *Point clouds*: ScanNet++ reference = Faro-mesh vertices (120k–980k);
     KITTI = Velodyne accumulated at GT poses (434k–1.27M); query = SLAM
     ORB map points in both.
   - *GT-correspondence gate tracks scene size*: 0.15 m ScanNet++ vs 5 m
     KITTI (absolute perpendicular distance).
   - *TEASER++ (FPFH) voxel* per cell (0.02 indoor / 0.04 KITTI — each
     cell's own best, online-speed settings only).
   - *Per-cell solver/baseline configs* as already stated (ours ScanNet++
     k400/τ6/ns8000, KITTI full k600/τ9/ns2000 — same courtesy for all).
   - *Rotated Table 2 protocol is KITTI-only*: query rotated U[20,90]°
     about its centroid, 3 fixed draws/pair, matchers RE-RUN on the
     rotated maps, poses composed back — applied to every method equally.
B. **ScanNet++ headline** (~0.7 p + main table + fig:qual_scannetpp):
   ours-vs-all rows; strict 280/810, rot<5 356; significant vs every
   baseline on rotation, strict ties PCA-ICP; median 6.62° vs GT floor
   2.46°; "when the pose is correct scale is accurate" (4.4% on rot<5
   pairs — strict is rotation-limited). Then the two analyses:
   (1) ICP-basin: init within ~20° or dead, pairs at median ~135° — the
   quantified no-initialization argument; NO [U] oracle row/sentence
   (ditched, Ruey 2026-09-16 — see flow D). (2) MANHATTAN-ALIAS analysis (candidate failure panel): ICP
   rotation failures cluster at 90°/180° with near-correct t,s; line ICP
   >165° on 67.8% of pairs (orientation-free directions make the flip
   free) — the false-consensus confirmation, referenced from IV-B's close.
C. **KITTI outdoor — FULL MAPS ONLY here** (~0.5 p + Tables 1+2):
   motivation sentence (lines mostly evaluated in structured/indoor
   scenes — verified cites); Table 1 as-captured: identity start is
   NATURAL (same vehicle, 1.28° from GT — stated), ICP wins, said plainly;
   Table 2 query rotated U[20,90]°: identity ICPs 0/24, ours 7/24 strict
   beats all but LiDAR-VGGT [F] 12/24 (significance scoped: vs identity
   ICPs and Bartoli+SPN only; LiDAR-VGGT's edge = extent prior on OUR v74
   correspondences); by-offset degradation reported honestly (7/9, 4/9,
   1/6). NO submap content in this block (moved to F per Ruey 2026-09-14).
D. **NO ablation subsection (Ruey 2026-09-14: ablations are internal notes
   only — do not write them into §VI).** The tested-and-rejected material
   is available for an arXiv-extended appendix only if ever wanted —
   nothing in the 8 pages.
   **SUPERSEDED (Ruey 2026-09-16, pre-generation review): the "(t,s)
   post-refinement" row is DITCHED entirely** — no table row and no prose
   mention (it was only ever measured on the old 29-scene cell and
   converts no pairs). **The [U] oracle-init row/sentence is DITCHED
   too** — same old-cell provenance; the ICP-basin argument in flow B
   keeps ONLY the bank-verified numbers (basin 13/16, 11/16, 3/16, 0/16
   under +10/+20/+45/+90° and the ~135° median relative rotation) with no
   oracle-init figure. The [U] flag therefore does not appear in the
   paper at all. **Figures are FINAL as-is (Ruey: "all accurate now")** —
   no re-render of the KITTI-grid LiDAR-VGGT panels and no caption
   hedging about pose provenance.
E. **Runtime table** (\pend until Ruey confirms): named hardware, matcher
   GPU + solver CPU/GPU split; "no GPU implementation exists for any
   baseline solver in the Sim(3) setting" sentence.
F. **Submaps + limitations — the CLOSING block of §VI, AFTER runtime
   (Ruey 2026-09-14):** the rotated submap table (57 instances; nobody
   registers — best strict 3/57 = PCA-ICP [F]; ours the most rot<5;
   street-quarter 180° near-symmetry drives the flips) framed plainly as
   the open regime + fig:qual_kitti_submap if it lives here; then the
   remaining inline limitations in the same paragraph run: NCLT
   (self-match 100% / cross 0% — a cross-population limitation that
   SUPPORTS the cross-modal framing), rotation sensitivity on
   near-symmetric streets. Ends §VI on honest ground directly before the
   conclusion.

**SECTION ORDER AFTER §VI (Ruey 2026-09-14): §VII = CONCLUSION ONLY** —
no discussion/limitations section (limitations live inline in F above);
3-5 sentences past tense + future work (RAP).
**FUTURE-WORK ADDITION (Ruey 2026-09-16):** state that correspondence
ALIASING remains the open problem — it drives the submap failures, where
the aliased registration leaves t and s badly wrong — and that we
attempted a wavelet transform over the line graph to provide a
multi-resolution map representation (cite spectral graph wavelets:
Hammond, Vandergheynst & Gribonval, "Wavelets on Graphs via Spectral
Graph Theory", Appl. Comput. Harmon. Anal. 30(2):129–150, 2011 — add to
bib) **but it DID NOT WORK** (measured: the band-pass graph-wavelet
encoder variant was worse on both cells) — state the negative plainly;
resolving aliasing, by multi-resolution structure or otherwise, is left
as future work.
So §VII future work = aliasing/wavelet sentence + RAP-style dense
refinement sentence (the ≤1-sentence house guideline is overridden by
Ruey here).

## §VI content notes — expanded ScanNet++ results (2026-09-13, v74)

- Cell: **810 pairs** (~100 scenes; 837 usable, was 48). Ours (v74, tuned
  k400/τ6.0/sk0.05/ns8000/alt3, 11 seeds): rot <5° 356/810, <10° 437/810,
  med e_R 6.62°, strict 280/810, med t 0.868 m, med s 11.0%. Quote the GT
  rotation floor next to these per protocol.
- **ICP MANHATTAN-ALIAS ANALYSIS (Ruey's hypothesis, CONFIRMED from
  bt_scanfreeB.pkl):** ICP rotation failures concentrate on Manhattan
  symmetry elements while t/s stay near-correct on those same pairs.
  3D point ICP+PCA: 35.7% <15°, 8.5% at 90°±15, 20.6% >165°; on aliased
  pairs med s-err 14.2% (vs 3.5% when rot correct), t 2.82 m (vs 0.37).
  6D line ICP+PCA: **67.8% of pairs land >165°** — line directions are
  orientation-free, so a 180° flip fits them at zero residual.
  FRAMING (one ¶ + candidate failure-figure panel): local solvers align the
  room's box — centroid/extent give t and s — then settle on a
  symmetry-related rotation of it; small translational/scalar residuals are
  NOT evidence of correct registration on Manhattan scenes, which is the
  local-solver twin of the false-consensus argument and what position-aware
  whole-map scoring disambiguates (ours: med e_R 6.62° on the same pairs).

## §VI content notes — KITTI outdoor story + two-table protocol (Ruey 2026-09-13)

**FRAMING (Ruey):** strong ScanNet++ results; line-based SLAM/maps are often
argued to favour indoor, man-made scenes [CITE — see sources below], so we
add an OUTDOOR test (KITTI mono->LiDAR). As captured we do not outperform
local methods, because both maps come from the SAME vehicle in real time, so
the relative rotation is already near identity and ICP's local refinement is
favoured. We then test the same maps with a large rotation offset, where we
outperform every method except LiDAR-VGGT, which uses extra prior
information.

**SOURCES for the "lines favour indoor / man-made scenes" motivation (found 2026-09-13;
VERIFY wording in the PDFs before citing — the literature says lines are abundant in
STRUCTURED MAN-MADE scenes (indoor AND urban) and are MOSTLY EVALUATED indoors, not that
they only work indoors; phrase it that way):**
- Pumarola et al., "PL-SLAM: Real-time monocular visual SLAM with points and lines", ICRA 2017
  — lines help in low-textured scenes, e.g. city / indoor "Manhattan worlds".
  https://dl.acm.org/doi/10.1109/ICRA.2017.7989522
- Shu et al., "Structure PLP-SLAM", ICRA 2023 (OUR mono front-end) — structural (line/plane) maps.
  https://arxiv.org/abs/2207.06058
- Gomez-Ojeda et al., "PL-SLAM: a Stereo SLAM System through the Combination of Points and
  Line Segments", T-RO 2019. https://arxiv.org/abs/1705.09479
- "Line Flow Based SLAM" (T-RO) — lines widely exist in man-made scenarios.
  https://arxiv.org/pdf/2009.09972
- Garforth & Webb, "Visual Appearance Analysis of Forest Scenes for Monocular SLAM" — VERIFIED
  abstract quote: "SLAM research, however, has mostly been conducted in structured human
  environments, and as such is poorly adapted to unstructured forests." https://arxiv.org/abs/1907.02824
- Liu et al., "3D Line Mapping Revisited" (LIMAP), CVPR 2023. https://arxiv.org/abs/2303.17504
- PlueckerNet (Liu et al., CVPR 2021) — line registration evaluated on indoor Structured3D
  (mostly parallel/perpendicular lines) and outdoor Semantic3D. https://arxiv.org/pdf/2012.01096

**PRECISION NOTES — apply at generation (measured, do not overstate):**
1. WHY ICP WINS AS CAPTURED is the SHARED VEHICLE FRAME, not "large maps are
   plane-aligned": identity start is 1.28 deg from GT median (max 6.21; 7/8
   pairs already <5 deg) on full maps, 2.10 deg on submaps (15/19 <5 deg).
   ICP mostly fixes scale and often WORSENS rotation (0.75->4.59 deg). Its
   basin is ~20 deg: back under 5 deg from +10/+20/+45/+90 deg = 13/16, 11/16,
   3/16, 0/16 (full).
2. LIDAR-VGGT'S EXTRA INFORMATION, as reimplemented in our harness
   (baselines/solvers.py::lidarvggt_sim3), is a BOUNDING-BOX / same-extent
   SCALE PRIOR s0 = D_r/D_q ([F] flag) fed OUR v74 correspondences — NOT a
   trajectory. **VERIFIED against arXiv:2511.01186 (2026-09-15): the
   ORIGINAL full system DOES require a trajectory — it "tightly couples
   LiDAR-inertial odometry with VGGT", with a pre-fusion module estimating
   coarse per-session scale before the post-fusion Sim(3). That full
   pipeline (LIO trajectory + sequential capture + per-session pre-fusion)
   is INAPPLICABLE to map-to-map registration, which is why our row
   transplants only its post-fusion registration term (the
   bbox-regularized Sim(3)) onto our correspondences. STATE BOTH in the
   paper: (a) the full system needs inputs our problem does not provide;
   (b) our row is our reconstruction of their registration term with the
   extent prior, flagged [F].** This scoping also contextualizes its
   Table-2 lead: the comparison is against the strongest transplantable
   piece of their system, not the system.
3. Significance in T2 (McNemar, n=24): ours beats 6D line ICP (p=0.016),
   3D point ICP (p=0.016), Bartoli+SPN (p=0.031); ties ICP+PCA rows
   (p=0.13-1.0). **The faithful trajectory-assisted LiDAR-VGGT row [T]
   leads ours significantly (16 vs 7, p=0.0117)** — report with the
   trajectory framing (see remaining-items entry 0): it consumes the
   shared-platform odometry, unavailable cross-modally.
4. Seed protocol: Ours at 11 seeds in all cells (KITTI 5-seed rows were
   optimistic: full 5->4, submap 2->0).

**TABLE 1 — KITTI full, as captured (8 pairs; Ours 11 seeds)** strict / <10 / rot<5 / R med / t med / s% med:
  Ours 4/5/6/3.85/28.44/13.0 | Bartoli+SPN 1/3/-/6.20/65.2/55.4 | Bartoli+PN 0/2/-/12.79/49.5/17.1 |
  TEASER fed 1/2 (5/8 ret)/78.85 | TEASER FPFH 0/0/88.95 | 6D line ICP [F] 5/7/2.27/15.4/5.3 |
  3D point ICP [F] 1/6/2.60/34.1/16.7 | LiDAR-VGGT [F] 5/6/2.32/22.8/3.8 |
  6D line ICP+PCA [F] 3/4/3.15/14.8/8.3 | 3D point ICP+PCA [F] 1/4/8.61/62.0/19.8.
  Submap (19): Ours 0/1, rot<5 8, rot<10 14, R med 5.58, s 76.8% (limitation: matcher-bound,
  aliasing; ~0.1-0.3% of top-1000 pass the GT gate).

**TABLE 2 — KITTI full, query rotated U[20,90] deg about its centroid, 3 fixed draws/pair
(24; median offset 58 deg), every method re-run (matchers re-run on rotated maps), poses
composed back, scored vs original GT** strict / <10 / rot<5 / rot<10 / R med / t med / s% med:
  Ours 7/16/12/17/5.03/33.38/7.0 | Bartoli+SPN 1/4/8/15/8.29/72.3/86.5 | Bartoli+PN 0/0/0/0/52.68 |
  TEASER fed 1/1/2/3 (11/24 ret) | TEASER FPFH 0/0/0/0/160.3 | 6D line ICP 0/3/3/6/37.24 |
  3D point ICP 0/4/2/9/16.70 | LiDAR-VGGT [F] 12/18/15/19/2.59/25.1/6.1 |
  6D line ICP+PCA 6/6/7/10/34.00 | 3D point ICP+PCA 3/12/12/12/8.61 (IDENTICAL to Table 1 —
  PCA is rotation-covariant; doubles as a harness sanity check).
  Ours by offset: rot<5 7/9 (20-45), 4/9 (45-70), 1/6 (70-90); LiDAR-VGGT 7/9, 6/9, 2/6 on the
  same (v74) correspondences -> our matcher is not fully rotation-invariant on street maps.

**TABLE 2 — KITTI SUBMAP, rotated U[20,90] (57; median 54 deg)** strict / <10 / rot<5 / rot<10 / R med:
  Ours 0/1/2/11/175.2 | Bartoli+SPN 0/0/1/4/170.7 | Bartoli+PN 0/0/0/1/62.8 | TEASER fed 0/0/0/0 (16/57 ret) |
  TEASER FPFH 0/0/0/1/153.0 | 6D line ICP 0/0/1/3/45.1 | 3D point ICP 0/4/5/14/23.9 | LiDAR-VGGT 0/0/1/4/162.8 |
  6D line ICP+PCA 0/2/1/2/143.7 | 3D point ICP+PCA 3/6/6/9/168.6 (identical to Table 1, rotation-covariant).
  NOBODY registers rotated submaps (best strict 3/57 = PCA-ICP). Ours' rotation collapses to 175 deg median
  (street quarter vs whole map is near-symmetric under 180 deg; matches the flip test 2/57). FRAME SUBMAPS AS A
  LIMITATION (partial overlap on repetitive streets, matcher-bound); the rotated-offset argument is a FULL-MAP result.

**SOLVER CONFIG PER CELL — FINAL (Ruey 2026-09-13):** tuned per cell, stated in the paper (same
best-config-per-cell rule as every baseline). ScanNet++ k400/tau6/sk0.05/ns8000; KITTI full
k600/tau9/sk0.3/ns2000 (Tables 1 & 2); KITTI submap k400/tau6/sk0.05/ns8000 (rotated table only). 11 seeds.

**SUBMAP PRESENTATION DECISION (Ruey 2026-09-13):** submaps appear ONLY as the ROTATED table
(Table 2 submap, 57 instances) — framed as a LIMITATION, not a result we solve. No as-captured submap
table. Ours row = shared cfg k400/tau6/sk0.05/ns8000, 11 seeds: ret 57/57, strict 0, <10 1, rot<5 7,
rot<10 9, R med 149.35 / mean 110.65, t 205.95/324.17, s% 57.0/78.3 (most rot<5 of any method; nobody
registers: best strict 3/57 = 3D point ICP+PCA [F]).

**SUBMAP SOLVER TUNE on BOTH tables at once (2026-09-13, tools/kitti_submap_tune.py; 19 as-captured +
57 rotated instances, GPU, 48 configs @5 seeds -> top-5 @11 seeds).** Winner = k400/tau6/skew0.05/ns8000,
i.e. THE SAME CONFIG AS THE FINAL ScanNet++ SOLVER. @11 seeds vs current submap table cfg (k1000/tau9/sk0.1/ns2000):
  T1 as-captured rot<5 9 vs 8, rot<10 14 vs 14, strict 0 vs 0, R med 5.50 vs 5.58, s% 58.3 vs 76.8
  T2 rotated     rot<5 7 vs 2, rot<10 9 vs 11, strict 0 vs 0, R med 149.4 vs 175.2
No strict success in either table for any config -> submaps stay a LIMITATION; the tune's value is that ONE
solver config (k400/tau6/sk0.05/ns8000) can be used in ALL cells (KITTI full at that cfg, 11 seeds: strict 4,
rot<5 6, R med 4.25 — same strict as its own table cfg).

**Supporting experiments (appendix candidates):** PCA flip test — only Ours recovers flipped
starts (full 6/24 rot<5 vs 0/24 both ICPs); anti-aliasing filters, bigger pool (topk to 5000),
(t,s) ICP post-refinement, PCA pre-alignment — none convert KITTI pairs (all REJECTED).
Tools: tools/kitti_rotated_table.py, inspect_line_icp_kitti.py, kitti_pca_prealign.py,
kitti_alias_study.py, kitti_bigtopk.py; data evaluation/kitti_*.jsonl.

## §VI content notes — RUNTIME table (2026-09-13, tools/runtime_table.py, evaluation/runtime_table.jsonl)

Intel Core Ultra 9 285K (24 cores) + RTX 5090; sequential, one solver run per pair, file I/O excluded,
first pair per method = warm-up; matcher ALWAYS on GPU (Ruey); Ours CPU/GPU differ only in the solver.
Competitive methods only (Ruey). Seconds per pair, median (mean):
  ScanNet++ (49): Ours GPU 0.091 (0.093) [matcher 0.013 + solver 0.078] | Ours CPU 0.468 (0.474) |
    Bartoli+SPN 0.101 | LiDAR-VGGT [F] 0.102 | 3D point ICP+PCA [F] 0.861 (0.902)
  KITTI full (7): Ours GPU 0.115 (0.431) | Ours CPU 0.216 (0.542) | LiDAR-VGGT [F] 0.108 (0.133) |
    6D line ICP [F] 4.633 (15.15) | 6D line ICP+PCA [F] 7.218 (26.94) | 3D point ICP+PCA [F] 1.054 (1.513)
  KITTI means dominated by seq 00 (4840 query / 9008 ref lines). GPU gain is larger on ScanNet++ because its
  config uses nsamp 8000 (alternation moves to GPU at >=8000 hypotheses); KITTI full uses nsamp 2000.
GPU AVAILABILITY OF BASELINES (web check 2026-09-13): no GPU implementation of any baseline SOLVER in the
Sim(3) setting — TEASER++ is C++/CPU (no CUDA); Open3D CUDA ICP is rigid only (no scaling option);
Open3D FPFH has CUDA but TEASER++'s solver does not; no public GPU line ICP / Bartoli code; LiDAR-VGGT
code not released (only an evaluation toolkit is promised). Suggested sentence: "No GPU implementation
exists for any baseline solver in the Sim(3) setting we evaluate; GPU components exist only for rigid ICP
and FPFH extraction (Open3D), which do not estimate scale."

## CITATION POLICY (Ruey 2026-09-13: established sources only; full audit done)

**NO GHOST CITATIONS (Ruey 2026-09-15).** Every citation must do a job the
sentence depends on: it names the method being compared/extended, sources a
specific claim or number, or credits the exact technique used. At
generation: (a) no decorative cite-piles ([3-7]-style dumps) — if several
works share one claim, cite the one or two that best establish it; (b) any
bib entry not attached to a purposeful sentence is CUT from reference.bib
(the 88-entry file is a superset, not a quota); (c) each related-work
paragraph cites only what its named-gap argument uses; (d) the survey's
"extra recency" one-liners (e.g. LightGlueStick, PL2Map, RLPR, Kolpakov,
Friedman) are dropped unless a sentence genuinely needs them.

All 88 bib entries venue-verified 2026-09-13 (two-agent audit vs publisher/
CVF/PMLR/dblp/proceedings-TOC pages). Rules for generation:
- **Cite ONLY established venues**, with these deliberate arXiv exceptions,
  each load-bearing and irreplaceable: **LiDAR-VGGT** (related work only since
  2026-11-06, not a baseline; fill real title/authors from arXiv:2511.01186 at generation), **VLMA** (the only
  visual↔LiDAR map system). Cite both as arXiv preprints, no venue claimed.
- **DO NOT CITE**: MEG-Net (DOI 404s, paper unlocatable — DELETED from bib;
  the related-work ¶3 "only post-2021 learned 3D line matcher" one-liner is
  DROPPED), Cross3DReg (withdrawn from ICLR 2026), Friedman/Sturmfels and
  Paired-CSLiDAR and SupeRANSAC and MR.ScaleMaster (preprint-only,
  decorative — drop unless a landed venue appears).
- **PhotoReg is NOT ICRA 2025** (absent from the official proceedings TOC;
  authors list it under review) — if cited in ¶1's splat-registration
  sentence, cite as arXiv or lean on GaussReg (ECCV'24) + SIREN (CoRL'25)
  which are published.
- Corrections applied to the bib: RAP = ECCV 2026 (arXiv:2512.01850);
  PL2Map = IROS 2025; NeRFuser = ISRR 2024; GeDi = TPAMI 45(3):3979-3985;
  Line Flow's published T-RO title differs from arXiv; Garforth = ICRA 2019;
  LightGlueStick is a WORKSHOP paper (ICCVW'25 — fine as the optional
  one-liner, labeled as such or dropped).

## Remaining open items at generation time (updated 2026-09-15)

0. **DONE (2026-09-15): faithful two-stage LiDAR-VGGT on KITTI — FINAL
   ROW NUMBERS.** Implementation: KISS-ICP (v1.3, CPU, 133 Hz) over the
   raw Velodyne scans of all sequences -> ESTIMATED LiDAR odometry;
   pre-fusion = timestamp-matched Umeyama-with-scale of the mono SLAM's
   ESTIMATED keyframe trajectory onto it (no dataset/GT poses anywhere);
   post-fusion = byte-identical bbox-regularized RANSAC on the same v74
   correspondences, s0 = trajectory scale. beta swept {1e-4..1e-1, 1.0},
   best-per-cell = beta 1.0 (declared like every baseline sweep). Tool:
   tools/lidarvggt_faithful.py; results evaluation/lidarvggt_faithful_t{1,2}.json.
   PRE-FUSION ACCURACY (report it): s0 within 0.1-0.4% of s_gt on all 8
   full maps, R0 median ~0.7 deg — the trajectory route nearly solves
   same-platform pairs by itself, which is exactly why cross-modal
   registration WITHOUT a shared trajectory is the general problem.
   **FINAL ROW (annotation [T] = trajectory-assisted, distinct from [F]):**
     T1 KITTI full (8):   strict 6/8, rot<5 6, R med 2.22, t 18.6, s% 0.31
     T2 full rotated (24): strict 16/24, rot<5 16, R med 3.22, s% 0.45
       — McNemar vs Ours: 10-vs-1 discordant, p=0.0117 -> ITS LEAD IS NOW
       SIGNIFICANT; phrase as "ours outperforms every method that does not
       consume the shared-platform trajectory; the trajectory-assisted row,
       an input unavailable to any cross-modal-only method (and absent on
       ScanNet++ where their pipeline cannot run), leads under rotation."
     T2 submap rotated (57): strict 0/57, rot<10 <=2, R med ~142-164
       — even trajectory-assisted, NOBODY registers rotated submaps
       (scale right at 1.15%, rotation aliased: matcher-bound).
   ScanNet++ row unchanged ([F] extent term; pipeline inapplicable).
   Old extent-only KITTI numbers (T1 5/8, T2 12/24) are retired.

1. ~~RUNTIME~~ — CONFIRMED FINAL (Ruey 2026-09-15); plain numbers.
2. **The 2 diagrams (fig:pipeline, fig:scaleplucker) are rendered IN LATEX
   (TikZ) at generation** (Ruey 2026-09-15) — my deliverable inside the
   one-shot, not an external asset; add tikz to the preamble.
3. ~~The 3 qualitative captures~~ — **READY (2026-09-15), verified visually**:
   `paper/figs/fig1_teaser_composite.pdf` (teaser: mono map | laser-scan map
   -> Sim(3) registration -> registered; in-figure label says "LiDAR line
   map" — caption clarifies terrestrial laser scan per wording rule),
   `paper/figs/qual_scannet_grid.pdf` (Bathroom+Bedroom × Ours/PCA-ICP/
   LiDAR-VGGT/GT), `paper/figs/qual_kitti_grid.pdf` (KITTI 05 @66° +
   KITTI 00 @84° rotated × Ours/LiDAR-VGGT/6D-line-ICP-PCA/GT).
   RESOLVED (Ruey 2026-09-16): the figures are FINAL and accurate as-is —
   no re-render, no caption hedging about the LiDAR-VGGT panels' pose
   provenance.
4. Metric-depth rebuttal: pull Depth Anything V2/DA3's OWN accuracy numbers
   at generation (see intro ¶1b note).
5. Abstract + conclusion written at generation per plan.

---

## Solver normalization audit (2026-09-17, Ruey asked "is alpha necessary if we tune right?")

### Where normalization appears in the full pipeline
1. **Definitional (cannot be removed)** -- unit directions in `segments_to_plucker`
   (sim3_solver.py:72); affine-Grassmann basis orthonormalization in `_yz_np`
   (199-202) and its network twin in `graff_knn_idx`/`graff_YP` (model.py:86-110),
   incl. vec(P) with sqrt2 off-diagonals.
2. **Scene-scale (the design choices)** -- solver **alpha** = 1/median reference foot
   radius, both clouds scaled (sim3_solver.py:104-107), undone as `t /= alpha` (525/554);
   **matcher moment whitening** by the QUERY moment std (134-139), where alpha cancels
   exactly so it is an independent normalization; its **training-side duplicate**
   (dataloader.py:145-153); the encoder's **per-cloud sigma**, which divides p0 inside
   `graff_knn_idx` but is BYPASSED in the features (`graff_YP(raw, c_, ones_like)`),
   so sigma survives only in the k-NN graph topology; the equivariant origin c.
3. **Scale-free gates** -- the skew gate divides by the per-cloud median foot radius
   inside `solve_sim3` (~484-492). tau/cost_max are NOT normalized but are calibrated
   in alpha units.
4. **Learned/architectural** -- GroupNorm(4) in every MLP (model.py:33), L2-normalized
   descriptors (360-361), Sinkhorn row/col (mu 0.1, 30 iters, learned marginals), 1/sqrt(d)
   attention. `canonicalize_sign` is a sign canon, matcher-side, no-op under graff.

### MEASURED: alpha is a ROTATION-ACCURACY device, not a calibration device
Method: no solver flag was added (CLAUDE.md). `tools/test_no_prenorm.py` passes a SHIM
holding raw-metric Plucker lines with alpha=1; parity-checked bit-identical on 6 pairs.

**Paired, ScanNet++ all 810 pairs, 5 seeds, same pairs both arms** (the headline number):
    prenorm ON  (tau6/skew0.05):  strict 278  rot<5 358  rot<10 439  R med 6.56  s% 10.3
    prenorm OFF (tau6/skew0.10):  strict 266  rot<5 335  rot<10 438  R med 7.18  s% 10.1
    McNemar strict  ON-only 45, OFF-only 33  p = 0.21    TIE
    McNemar rot<5   ON-only 42, OFF-only 19  p = 0.0044  ON WINS (+23 rotations)
So alpha is worth ~23 rotation successes and 0.6 deg of median rotation, and NOTHING on
the strict gate -- consistent with ScanNet++ scale error being dominated by rotation
failures. NOTE an n=200/3-seed sweep read this as a tie (64 vs 61): UNDERPOWERED.

**The single-calibration justification does NOT reproduce.** CLAUDE.md (2026-08-20) records
that without alpha the optimal tau moved 4 deg indoors -> 45-90 outdoors. On the current
stack it does not:
  - KITTI full (n=8, used ONLY to locate the optimum, never to rank -- Ruey: KITTI is
    misleading): OFF best strict per tau = {1:4, 2:4, 4:4, **6:5, 9:5**, 15:4, 30:1, 45:2,
    60:1, 90:0}. The OFF optimum sits at tau 6-9, the SAME place as ON's tuned tau 9; the apparent `skew` shift (0.3 -> 1.0) is PLATEAU NOISE, not units -- see below.
  - ScanNet++ split by scene radius, quintile tails (n=162/half, 0.63-1.70 m vs 3.15-6.77 m,
    2.61x separation): **optimum SAME across scale in BOTH arms** -- ON tau 6 / tau 6,
    OFF tau 4 / tau 4. An earlier median split (1.62x separation) showed 6 -> 4 in both arms
    identically, i.e. one grid step of noise on a plateau, not an alpha effect.
  - Away from the peak, OFF is FLATTER (median split, strict at tau 1: OFF 44 vs ON 32 small,
    51 vs 42 large). alpha buys PEAK HEIGHT, not operating-point robustness -- the reverse of
    how it is credited.

**DECISION: keep alpha** -- it wins rotation significantly and costs nothing. But state its
justification correctly: rotation accuracy on aliased scenes, NOT "single calibration across
scene scales". **Honest limit of this evidence**: ScanNet++ spans only 2.6x (tails) to 10x
(min-max) in scene radius, while alpha spans **544x** across the three cells
(1/alpha: ScanNet++ med 2.28 m, KITTI full med 129.8 m, submap med 109.3 m). The cross-cell
range is NOT tested by any of this.

Artifacts: evaluation/no_prenorm_sweep.jsonl, prenorm_paired_scannet.json,
prenorm_scalesplit.json, prenorm_scalesplit_q20.json; tools/test_no_prenorm.py.

### WHERE alpha acts, isolated (2026-09-17, numerical) -- CORRECTS the skew remark above
The skew gate is **provably alpha-invariant**: `|(d1 x d2).(f2-f1)| > skew_min * median||f||`
carries length on both sides, and its accept masks are **bit-identical ON vs OFF** at
skew_min 0.05/0.3/1.0 on 5 pairs (feet scale by exactly alpha, max rel dev 1.7e-07).
skew_min therefore needs NO re-tuning off-normalization, and alpha's entire measured
effect lives in the **G(2,4) lift**.

Mechanism: `_yz_np` builds c0 = [f, **1**]/||[f, 1]|| -- a HARD-CODED homogeneous 1 -- and
`_alternate` shares that anchor (`eta = 1/sqrt(1 + ||fr||^2)`). So **tau and cost_max are
calibrated against that 1** (i.e. in alpha units) while skew_min is not. alpha's only job is
to put the median foot radius AT that 1 -- it is a CHOICE OF LENGTH UNIT, not a prior.

Fraction of random line pairs passing tau=6 (false agreement; lower = more discriminative),
scene scaled by k about the alpha-normalized frame:
    k       0.001   0.01    0.1    0.3     1      3     10    100   1000
    pair A   2.55   2.55   2.50   1.88  [0.68] 0.45   0.83   2.35   2.83
    pair D   1.30   1.30   1.25   1.18  [0.60] 0.30   0.33   2.30   4.28
Minimized at k ~ 1-3, degrading in BOTH directions. With alpha off ScanNet++ sits at
k ~ 2.3 (nearly free -- why that cell reads as a near-tie) but KITTI sits at k ~ 130, where
false agreement is 2-4x higher. That is why alpha is worth +23 rotations, and why the effect
grows with a benchmark's scale spread.

### UNIT INVARIANCE -- the clean way to state what alpha is (2026-09-17, measured)
Same scene, same correspondences, same seed, fed in different UNITS; t converted back to
metres before comparison. Deviation from the metres run:

  alpha ON (shipped)        dR (deg)      d|t| (m)     ds (rel)
    mm / ft / km          1e-5 .. 3e-5   3e-7 .. 8e-7  3e-8 .. 1e-7   = round-off
  alpha OFF (raw units)
    ScanNet++  mm           15.53          1.91         0.183
    ScanNet++  km            7.63          9.21         1.149
    KITTI      km            3.66         52.06         0.023

So **the shipped solver is invariant to the unit of its input; without alpha it is not.**
This is the honest framing for the paper: alpha is NOT a normalization of the data and NOT
a prior -- it is the **length unit of the criterion** ("tau is measured in units of the
reference map's median foot radius"), which is what makes the G(2,4)/alternation cost
DIMENSIONLESS. A criterion that compares an angle (dimensionless) against a position
(metres) must fix a length unit; alpha is the minimal way to do it.

**TRAP -- alpha CANNOT be replaced by per-cloud normalization inside the cost.** The skew
gate may divide by each cloud's own median radius because it is evaluated on ONE cloud at a
time (a degeneracy check). The alternation cost and the G(2,4) score compare the query
mapped by (R,t,s) AGAINST the reference, so the only admissible length is the REFERENCE
frame's -- dividing each cloud by its own radius would cancel the scale ratio s, i.e. the
quantity being estimated. Moving alpha "inside the criterion" is therefore a presentational
change only; it is mathematically what is already shipped.

---

## CONTRIBUTIONS — rewritten 2026-10-08 (Ruey: three contributions = the
## cross-modal pipeline, ScalePluckerNet, the line-based Sim(3) solver;
## synthetic data is NOT a headline contribution any more)

Synthetic data moves OUT of the bullet list and becomes a closing sentence,
because it is a CONSEQUENCE of the invariance rather than a third independent
claim — and as a bullet it invites the reviewer to attack the synthetic-to-real
gap, where as a corollary it reads as something the invariance buys.

```latex
\begin{itemize}\setlength{\itemsep}{1pt}
  \item \textbf{Cross-modal map registration at unknown scale}, posed and
  solved end to end. A line map produced by monocular SLAM --- scale-free,
  fragmented, and carrying no photometric descriptor the other sensor shares ---
  is registered to a LiDAR or laser-scan line map from geometry alone, with no
  metric scale, no pose prior and no assumption that the two maps start
  approximately aligned. Line-based registration and cross-modal registration
  have each been studied under a known scale, that is in $\mathrm{SE}(3)$; we
  show that the $\Simthree$ problem between two maps is solvable, and we solve
  it indoors, outdoors, and under partial overlap (\cref{sec:experiments}).

  \item \textbf{ScalePluckerNet}, a line descriptor that is \emph{exactly}
  invariant to $\Simthree$ and to the Pl\"ucker sign, obtained by encoding only
  angles and pooling them over neighbourhoods defined by rank rather than by
  distance. Ranks are taken as quantiles, so a neighbourhood denotes the same
  geometry in a sparse map and a dense one. Because the invariance is
  structural rather than learned, the matcher never has to acquire scale
  tolerance from data, and nothing in its training distribution needs to
  anticipate the scale ratio it will meet at test time
  (\cref{sec:method_matcher}).

  \item A \textbf{similarity estimator requiring no initialisation}. It draws
  two-line minimal samples, certifies each for scale observability before
  solving it --- under $\Simthree$ a coplanar or concurrent pair is
  scale-degenerate yet fits its own two correspondences exactly, so no residual
  test can reject it --- generates and polishes hypotheses in closed form, and
  resolves the rotation ambiguity that two lines leave open by whole-map
  agreement on the same geometric criterion used to score them. A local
  residual cannot make that decision, because the competing hypothesis is a
  $180^\circ$ alias that explains the sample as well as the truth
  (\cref{sec:method_solver}).
\end{itemize}

Training uses no real data. That is practical here because a line map is a
low-dimensional geometric object, so the synthetic-to-real gap reduces to a
handful of nameable effects --- fragmentation, partial overlap, endpoint noise,
trajectory drift --- which can be injected directly (\cref{sec:data}).
```

TWO WORDING CORRECTIONS to the draft this replaced:
 * "intra-line angles" -> "INTER-line angles". The invariant is the angle
   BETWEEN two lines; "intra-line" names a property of one line, which has no
   angle.
 * "Because geometric descriptors change when a map is rescaled due to the
   scale gap" is circular. Non-circular version: descriptors built from metric
   quantities (lengths, point-to-line distances, absolute positions) are not
   scale-invariant, so the same structure at a different metric scale yields a
   different descriptor.

UNVERIFIED CLAIM IN BULLET 1, flagged deliberately: "line-based registration
and cross-modal registration have each been studied under a known scale" rests
on OUR OWN survey. It matches everything found (GraffMatch, Shin ICCV'25 and
the recent point-based cross-modal work are all SE(3)-only, and RAP's own TODO
lists metric-scale differences as future work). If it is to be upgraded to "to
our knowledge the first", do one more targeted search for Sim(3) map-to-map
work first so the phrasing is defensible in rebuttal.

### ⚠ RETRACTED ARGUMENT — do not use the "no scale prior is necessary" line
I drafted a solver-motivation paragraph arguing that our lack of a scale prior
is NECESSARY, on the theory that a scale prior cannot be scale-invariant. **The
stress test of 2026-10-08 is counter-evidence.** LiDAR-VGGT [F] carries a scale
prior (beta=0.1, the strongest in its grid, is the config that won its sweep)
and is FLAT across a 1000x scale-ratio range, because the prior anchors to
`s0 = D_r/D_q`, the bounding-box extent RATIO, which is itself data-derived and
scale-covariant, with a relative penalty `(s/s0-1)^2`. So a prior on a COVARIANT
quantity preserves equivariance; only a prior on an ABSOLUTE scale would break.
The argument against the extent-ratio prior must therefore be PARTIAL OVERLAP
--- where `D_r/D_q` stops being a valid scale estimate at all, which is exactly
why it carries the [F] privileged-input flag --- and NOT scale magnitude.

### THE SENTENCE THE SOLVER SECTION ACTUALLY WANTS (measured, mechanism in hand)
A Sim(3) consensus criterion must be SCALE-FREE. Bartoli's Sim(3) RANSAC, fed
the identical correspondences, swings 31.2pp across the scale ratio and reaches
4365% scale error, because its inlier gate is `||m_t - m_r|| < tau * s` --- a
threshold proportional to the ESTIMATED scale, which closes on nothing when the
required scale is small, admits everything when it is large, and, because it
grows with s, actively rewards oversized scale. Ours thresholds an ANGLE and
never a length, which is why its curve is a straight line. (Note for honesty:
two cloud-based baselines achieve equivariance by other routes and are equally
flat, so this is a claim about the CRITERION, not a general superiority claim.)

## Failure awareness / false consensus evidence (2026-11-09, v117, q3200 cells; evaluation/solver_tune_v117/confidence_report.txt)
- Reporting convention to adopt: strict recall + median rot / scale / trans error over the successful pairs (always next to recall).
- The consensus score itself (G(2,4) inlier count) is a fair failure detector indoors (AUC .81) but INVERTED on Spires (.43; flipped
  poses carry more inliers than correct ones, 245 vs 226): direct evidence of confidently wrong false consensus.
- A label-free rotation MARGIN (1 - best rival-rotation hypothesis count / winner's count, rival > 20 deg away) detects failures well:
  AUC .88 ScanNet++ / .80 space / .74 Spires, success-vs-flip .93 / .81 / .80. Accuracy-coverage: top-25% by margin = 85% strict on
  ScanNet++ (40% overall), 49% space (20%). Candidate figure: accuracy vs coverage per cell.
- Under zero correct correspondences the estimator still recovers rotation far above chance (rot<5 4-5% vs 0.0035%, rot<30 8-17% vs
  0.75%) from direction-correct aliases, never scale (strict 0-1%): graceful degradation to a coarse rotation.

## PlueckerNet fair comparison on Semantic3D (2026-12-04) -- numbers in `evaluation/pluckernet/RESULTS_fair_pn_2026-12-04.md`
- PN's 31.5 top-200 relies on rotations < ~82 deg and 100% sign-matched GT (released code/data apply no sign rule). With 50% random sign
  flips, a sign canon, centring and rotations to ~180 deg (x2), retrained PN reaches 24.8 @1x and falls to 23.6 @0.03x; ours (v124 fine-tuned
  on Semantic3D) is 27.1 at every scale, exact by construction, no sign rule. Ours from scratch peaks at epoch ~10 vs PN ~100 (same batch/epoch).

## Related work: prior Sim(3) LINE registration (search 2026-12-12)
Sim(3) line solvers exist but all take GIVEN (often hand-matched) correspondences: Bartoli & Sturm 2001/2004 (line motion
matrix; similarity alignment of line reconstructions); Morgan, Habib et al. PE&RS 2005 (photogrammetric model -> LiDAR,
3D lines, 7-parameter similarity, conjugate lines picked manually -- closest in spirit, cross-modal); He & Habib 2016
(closed-form coarse registration with linear features, manual matching); 2-line minimal similarity solver (arXiv
1608.00247). Automatic line registration exists only with scale fixed (Poreba & Goulette 2015; Al-Durgham & Habib 2014)
or SE(3) (PlueckerNet, GraffMatch). Claim: first CORRESPONDENCE-FREE Sim(3) line-map registration; the RANSAC baseline =
the automated Habib/Bartoli pipeline. (Habib papers: abstracts only -- check full texts.)

## Point baselines do not transfer (Spires evidence, 2026-12-12; Ruey: "we can just argue that point method doesn't transfer")
Spires 79 pairs, query = mono SLAM cloud (ORB / DROID dense / DPV-SLAM++) vs TLS: TEASER++ (FPFH, scale) 0 strict on ORB and
DROID; Sim(3)-TurboReg (same FPFH corr) 0; ColabSfM (learned RoITr, Sim(3), CVPR 2025) 10-pair pilot 0, 0% correct matches.
Not overlap: 84-100% of query points within 2 voxels of the TLS under GT. Not density: DROID 10-100x denser. Not the solver:
FPFH correct-correspondence share median 0-1.3% (0-5 correct per pair; evaluation/dense_maps/corr_diag/). Setup checked:
ColabSfM TLS -> transformed TLS 0.2-0.5 deg; TEASER/TurboReg pass synthetic Sim(3). Phrase: point features do not match
ACROSS modalities (they work within one); lines are what both modalities see alike. Still open (deferred by Ruey):
ColabSfM on all 79, a ScanNet++ check, BUFFER-X.

## Outdoor generalisation limits (2026-12-13/14) -- limitations / discussion material
- Spires fine-tunes memorise PLACES: training on 2-4 Spires sites lifts those sites to 30-60% strict while held-out sites stay at
  the zero-shot floor (LOSO, 5-10 / 79 strict). Grafts put the gain in the attention; halving the query destroys it (layout
  recognition, not local discriminative structure). Phrase: real outdoor data teaches places, not outdoor matching.
- KITTI-360 (mono 15 s segments vs fused laser map, 407 pairs): rotation recovered (v162 strict 53, rot<5 109) but translation
  coarse (strict + e_t < 2 m: 5); the GT-label rule cannot label drifting mono maps (GT median 3). Use only as a qualitative
  outdoor example, and report e_t next to strict whenever rotation/scale success is quoted outdoors.
- Encoder magnitude bins (pairwise foot-distance ratios per shell): stable under cropping but no cross-modal gain (v180 ties
  v162) -> the remaining gap is modality (which lines each sensor sees), not missing positional detail in the encoder.

## Solver ablation at 10% GT correspondences (Ruey 2026-12-17: "start a paper with an ablation with 10% gt correspondence"; "even if we go with global config it'll be good enough")
Protocol: GT oracle = every GT correspondence of a settled-set pair + random wrong ones to 10% inliers (`research/studies/scoring_ablation.py::corr`, INLIER 0.10), 1392 pairs (ScanNet++ 1072 / Spires 75 / space 245), 11 seeds, median-rotation seed per pair, strict = rot < 5 deg and scale < 10%, paired sign tests. Numbers: `evaluation/solver_sweep10/{summary_oracle,confirm/summary_oracle}.txt` (one parameter at a time around base = per-cell thr, nsamp 3000, rank_min 1e-3, refit 1).
- Global config (topk 600 / nsamp 3000 / thr 1.965, all cells) = within noise of the per-cell best everywhere: ALL strict 1297 vs per-cell 1289 (p .057); best single arm nsamp 2000 + 1.96 1298. Real cells agree (v156 587 vs 571 old presets p .048, v150 609 vs 608) at ~2.5x less time -> one config is the paper story, no per-cell tuning.
- Threshold: ALL strict 1.95 1288, 1.96 1299, 1.965 1297, 1.97 1288, 1.98 1277, 1.99 1202, 1.995 1120, 1.998 934 -- broad optimum, falls steadily above 1.98.
- nsamp: 250 1033, 500 1215, 1000 1280, 2000-16000 1288-1291 (saturates at 2000; Spires loses first below).
- rank_min: flat 0..1e-2 (1286-1289), 3e-2 1257 (p < .001); time falls with the share of samples kept.
- refit: 0 1285, 1 = 2 = 3 (1289-1290).
- Earlier design ablations on the same protocol to reuse (re-run with the final solver before quoting): sign + twin vs old 2 hypotheses (+177/-93 p 4e-7, 15% oracle), C2 family choice = 4 candidates at half the cost, reference-frame scoring + L2/exact refit (15%: 405 -> 429 strict), 2-line s > 0 essential (removing it 1297 -> 1279, p <= .001), certificate sigma_min AUC .960 vs inlier count .936 (real .927 vs .794).
- Every scale estimate in the solver passes the same single check, s > 0 (2026-12-17) -- one sentence in the method.
- NAIVE LINE RANSAC at 10% (2026-12-17, `research/studies/naive_ransac.py`, self-contained, results `evaluation/naive_ransac/summary_oracle.txt`): 2-line samples, all 4 query sign assignments -> Kabsch + Bartoli linear (t, s) (s <= 0 dropped), 6D Plücker L2 inlier filter (sign-blind, maps centred / unit RMS foot radius), L2 refit on the inliers. Strict / rot<5 per L2 threshold, ALL 1392: 0.02 129, 0.05 791, 0.1 1118, **0.2 1266 / 1278**, 0.5 983 -- sharply threshold-sensitive (ours flat over 1.96-1.975). Best per cell (ScanNet++ 0.2 988, Spires 0.1 69, space 0.2 214 = 1271) vs ours per-cell 1004 / 70 / 215 = 1289: +39/-21 p .027 (vs one shared 0.2: +43/-20 p .005; ScanNet++ +28/-12 p .017); rotation on the solved pairs median 1.24 vs 1.52 deg. With 4 candidates even a naive RANSAC solves ~91% at 10% inliers; the gap to ours is precision + threshold robustness, and on the REAL matcher (structured errors, false consensus) the gap is far larger (old PN-RANSAC baseline 281 vs 525 strict on ScanNet++) -- not yet run with this naive variant.
- **Naive RANSAC at 5% GT (2026-12-17, C++ `research/studies/naive_ransac_cpp/`, parity with numpy 528/530, 10% totals within ±2; `evaluation/naive_ransac/compare_norm_in05.txt`, mean-foot / RMS-radius frame, thresholds 0.02-0.5 incl. 0.15 / 0.3)**: 4 sign candidates + Bartoli (t,s) + 6D L2 inliers + L2 refit, 11 seeds, strict / 1392: ours (cell presets) 1241 vs naive at its best threshold per cell (0.3 / 0.1 / 0.3) 1216 (+63/-38 p .017); one shared threshold ranges 29 (0.02) .. 1190 (0.3) .. 779 (0.5). A median-foot / median-radius frame only shifts the best threshold (1221 at its best, n.s. vs mean) -- not used. (The earlier 5-threshold grid missed 0.3 and gave 1195.)
- **Sign family = s > 0 (2026-12-17; solver simplified, poses bit-identical)**: a 2-line sample gives 4 sign hypotheses (Kabsch on (d1, +-d2), each + its 180-deg twin); s > 0 alone keeps exactly one family. Argument: for skew lines (rank check) the reciprocal product w = d1.m2 + d2.m1 = +-|d1 x d2| h scales by s under Sim(3); flipping one line negates w, so the wrong family needs s < 0. Empirically one family on every one of 266k samples (oracle + real). No sign(d1.d2) rule or 2-line fit is needed. The naive RANSAC's s > 0 test does the same on 99.9% of samples (60 / 44,886 keep both: no rank check). Table rows (5% GT, top-600, `evaluation/table5/table.md`): "Naive RANSAC" (all 4 sign hypotheses, no s > 0), "+ s > 0", "Ours".
- **No sample test (2026-12-17; rank check removed)**: the estimator samples 2 lines and keeps s > 0, nothing else. Coplanar (parallel / intersecting) samples are degenerate, but their free DOF get filled in by noise and their hypotheses lose the inlier vote: a rank check (sigma_min of the 12 x 7 Jacobian) changed nothing -- strict R+s+t 1184 vs 1185 on the 5% GT oracle, 509 vs 509 / 539 vs 540 on real v156 / v150 -- and no speed (naive: neutral at every rank_min). s > 0 picks the sign family on skew samples (all but a measure-zero set). Paper story: "sample two lines, keep s > 0, the vote does the rest".
