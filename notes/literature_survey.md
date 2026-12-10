# Literature survey — cross-modal Sim(3) map registration (2026-09-05)

Deep sweep run at the scheduled 4:31am token refresh (Ruey's request 2026-09-05),
four parallel research agents, every venue verified against arXiv/publisher
pages at sweep time (exceptions marked UNVERIFIED). BibTeX for all entries:
`notes/literature_refs.bib` (79 entries). Extends, does not repeat,
`attic/2026-10-31_cleanup/docs/modality_study_plan.md` §13 and the `reference-crossmodal-baselines`
memory (FreeReg, CMRNet lineage, VLMA, Cross3DReg, LiDAR-VGGT, TEASER++,
GraffMatch/CLIPPER etc. — settled baseline set lives there).

## TOP BASELINE CANDIDATES (new since the settled §13.6 set)

1. **Shin et al., "Registration beyond Points" (ICCV 2025 Highlight,
   2507.17998, code: joomeok/GrassmannRegistration)** — THE direct competitor:
   registration of lines/planes by optimizing geodesic distance on the affine
   Grassmannian. Same manifold as our G(2,4), SE(3)-only, correspondence-based,
   no learning. Must appear as a baseline row AND as the related-work anchor
   (their optimizable geodesic cost vs our propose-and-verify under **Sim(3)**).
   Note: this IS the "Shin et al." whose BnB code the rotation study ran —
   no separate 2024 rotation paper exists.
2. **MEG-Net (Tang et al., IEEE IoT-J 2024)** — the ONLY post-2021 learned 3D
   line matcher in the PlueckerNet lineage (match-existence head +
   distillation, claims SOTA on PlueckerNet benchmarks). Still SE(3) —
   sharpens the "nobody does Sim(3)" claim. No code found → cite-only unless
   we reimplement the existence head (cheap, resembles our matchability head).
3. **MAC — 3D Registration with Maximal Cliques (CVPR 2023 Best Student
   Paper, code)** — modern graph-consensus SOTA; its maximum→maximal-clique
   move is an implicit admission that the largest consensus set can be wrong.
   Candidate consensus baseline on line midpoints, and a framing cite either way.
4. **PCM (Mangelson et al., ICRA 2018)** — we already ablated PCM internally;
   naming it as the formal consensus-consistency baseline connects our false-
   consensus experiment to the SLAM literature.

## NEW IDEAS WORTH TESTING (post-deadline or ablation-grade)

- **Negative/missing evidence in scoring** (Zach CVPR'08, Heinly ECCV'14):
  duplicate-structure SfM is corrected by *expected-but-absent* observations.
  Our G(2,4) score counts positive inliers only; a term penalizing reference
  lines that the hypothesis predicts should match but don't could break
  score ties between the true pose and an alias. Same epistemics as our
  whole-map criterion — literature-grounded extension.
- **Group-k consistency (Forsgren et al., IJRR 2024)**: pairwise-consistent-
  but-jointly-wrong sets provably defeat PCM; generalize to k-wise. Our own
  pairwise Sim(3)-consistency gate measurement (11× enrichment, alias caveat
  in CLAUDE.md) is the matcher-side version — group-k is the principled
  next step if we ever ship that gate.
- **Semantic disambiguation as foil** (SIREN CoRL 2025): they break splat-map
  aliasing with semantics; we break it with position-aware geometry. Clean
  contrast paragraph, and a possible future combination.
- **BUFFER-X (ICCV 2025)**: "zero-shot registration" via test-time adaptation
  (training-free) — the complementary strategy to our synthetic-only training.
  Worth one contrast sentence in §V.
- **Doppelgangers++ (CVPR 2025)**: visual-aliasing SOTA is moving TOWARD
  geometric features — the field converging on our thesis from the image side.

## KEY BIB CORRECTIONS

- `bartoli2003motion` → the correct cite is **CVPR 2001 / IJCV 57(3), 2004**
  (`bartoli2004line` in literature_refs.bib). Fix the key when the paper redo starts.
- "Ma et al. GMLD" (in old memory) **does not exist** — nearest real matches
  are Ma et al. 2004.04993 (2D GCN line matcher) and MEG-Net. Purge it.
- VLMA and SupeRANSAC remain arXiv preprints (no verified venue).

---

## Family 1 — Cross-modal / reconstruction↔reconstruction registration
(§13 memory covers I2P, camera-in-LiDAR-map, VLMA, cross-source PCR, LiDAR-VGGT)

### 1a. Splat/NeRF reconstruction registration — the closest "Sim(3) between reconstructions"
- **GaussReg** (ECCV 2024, 2407.05254) — first splat↔splat coarse-to-fine registration; no Sim(3)/scale claim → the gap is open. RELATED-WORK.
- **PhotoReg** (ICRA 2025, 2410.05044) — fuses monocular 3DGS models, explicitly resolving each model's arbitrary scale via depth-consistency + photometric refinement. **Nearest neighbor to our claim** — but appearance-mediated (needs rendering + 2D foundation models); cross-modal maps share no appearance → geometry-only Sim(3) remains ours. RELATED-WORK, near-baseline.
- **SIREN** (CoRL 2025, PMLR 305, 2502.06519) — initialization-free multi-robot GSplat registration via SEMANTICS, reports scale error. Foil: semantics vs our position-aware geometry against aliasing. RELATED-WORK/IDEA.
- **nerf2nerf** (ICRA 2023) — NeRF registration, rigid + known scale + human init; the limitations our setting removes. RELATED-WORK.
- **NeRFuser** (arXiv 2305.13307, UNVERIFIED venue) — scaled global NeRF registration via re-rendering + SfM; appearance-mediated. RELATED-WORK.
- **LoopSplat** (3DV 2025 Oral, 2408.10154) — splat-registration loop closure, RGB-D so metric. RELATED-WORK.

### 1b. Other cross-modal/cross-source
- **Paired-CSLiDAR** (arXiv 2605.00634, 2026, UNVERIFIED) — aerial↔ground LiDAR benchmark; open even same-modality/metric. RELATED-WORK.
- **Colmap-PCD** (ICRA 2024, 2310.05504, code) — anchors SfM to a LiDAR map, scale fixed by the LiDAR map, needs raw images + I2P matching. Conceptual contrast: we align the *finished maps* from geometry alone. RELATED-WORK.
- **(LC)²** (RA-L 2023, 2304.08660, code) — LiDAR↔camera place recognition via shared 2.5D embedding; retrieval front-end complementary to our metric back-end. RELATED-WORK.
- **ModaLink** (IROS 2024, 2403.18762) — image↔point-cloud place recognition; retrieval only. RELATED-WORK.
- **RLPR** (RA-L 2026, 2603.07920) — radar↔LiDAR place recognition; the map-reuse trend extends to radar, all SE(3)/retrieval. RELATED-WORK.

**Positioning takeaway (verified across the sweep): in reconstruction↔reconstruction registration only PhotoReg, SIREN, NeRFuser touch scale at all — all appearance- or semantics-mediated, none cross-modal, none line-based.**

## Family 2 — 3D line matching, line-based registration, line maps
- **PlueckerNet** (CVPR 2021, 2012.01096, code) — our backbone/lineage; SE(3)-only ancestor whose scale collapse we fix. BASELINE (A2).
- **MEG-Net** (IEEE IoT-J 2024, no code) — see top candidates. BASELINE candidate/cite.
- **Bartoli & Sturm** (CVPR 2001 / IJCV 2004) — 3D line motion matrix; foundational + our B2 solver baseline. Fix bib year.
- **LIMAP** (CVPR 2023 Highlight, 2303.17504, code) — standard multi-view line mapping; the source of line maps our task consumes. RELATED-WORK.
- **GlueStick** (ICCV 2023, code) / **LightGlueStick** (ICCVW 2025, 2510.16438, code) — 2D point+line matching SOTA; appearance descriptors don't transfer across modalities → motivates geometry-only 3D matching. RELATED-WORK.
- **LineTR** (RA-L 2021, code) — learned 2D line descriptor. RELATED-WORK.
- **AirSLAM** (T-RO 2025, 2408.03520, code) — SOTA point-line SLAM with line-based relocalization; single-modality, metric. RELATED-WORK (map producer).
- **PL2Map++** (arXiv 2502.20814, UNVERIFIED) — point-line map regression relocalization; 2025 activity marker. RELATED-WORK.
- **Fully Geometric Panoramic Localization** (CVPR 2024, 2403.19904) — localization from LINE GEOMETRY ALONE (no descriptors, no training) across severe condition change. Best external support for the appearance-free premise. RELATED-WORK/IDEA.

## Family 3 — Grassmannian / subspace embeddings
- **GraffMatch** (RA-L 2023) + **Lusk & How IROS 2022** (Grassmannian loop-closure association) + **CLIPPER** (ICRA 2021, code) — same Graff embedding used as a PAIRWISE invariant with consensus (clique) matching; our A4/B5 baseline family and the false-consensus foil.
- **Shin et al.** (ICCV 2025 Highlight, code) — see top candidates. BASELINE.
- **Lim, Wong, Ye** (FoCM 2021, 1807.10883) + **Ye & Lim** (SIMAX 2016) — the mathematical foundation for Graff(k,n) ⊂ Gr(k+1,n+1) and principal-angle/chordal metrics. FOUNDATIONAL cites for §III.
- **Kolpakov & Werman** (PRL 2024) — Grassmannian quadratic-assignment point matching; the embedding is a live tool. RELATED-WORK.
- **Friedman, Rosana, Sturmfels** (arXiv 2601.22843, 2026, UNVERIFIED) — "Grassmann distance degree" for line-variety distance optimization; current mathematical interest in exactly our object. RELATED-WORK (theory).
- **SE-Sync** (IJRR 2019) — chordal-metric certifiable estimation is standard in robotics; frames our chordal G(2,4) scoring as principled. RELATED-WORK.

## Family 4 — Sim(3)/scale solvers, robust estimation, consensus theory
- **Umeyama** (TPAMI 1991) — canonical closed-form Sim(3) LS; our B4a. BASELINE.
- **TEASER** (T-RO 2020, code) + **Yang & Carlone** (RSS 2019) — certifiable registration with TLS scale via ADAPTIVE VOTING — the consensus-style scale estimator our criterion is argued to beat. BASELINE (B4b) + cite.
- **Go-ICP** (TPAMI 2016) — global optimality lineage, SE(3)-only; a globally-optimal wrong objective is still wrong — our point. RELATED-WORK.
- **Wang, Chen, Wang** (Sensors 2020) — rare Sim(3) BnB via decomposition; documents 7-DoF BnB cost. RELATED-WORK.
- **DEGENSAC** (CVPR 2005) / **QDEGSAC** (CVPR 2006) — high-consensus wrong models under degeneracy; QDEGSAC's "consistent but never verified unique" = our confidently-wrong-consensus claim, 20 years early. Ancestors of our skew gate. RELATED-WORK (load-bearing).
- **Chin, Cai, Neumann** (ECCV 2018) — consensus maximization NP-/APX-/W[1]-hard. Framing: we don't solve max-consensus better, we change the objective because the objective is wrong on repetitive structure. RELATED-WORK (load-bearing).
- **MAC** (CVPR 2023, code) — see top candidates.
- **SupeRANSAC** (arXiv 2506.04803, 2025, UNVERIFIED) — engineered RANSAC SOTA; its per-problem degeneracy checks are load-bearing. RELATED-WORK.
- **Tuna et al.** (T-FR 2025, 2408.11809) — field study: degeneracy-awareness, not more consensus, fixes registration in ill-conditioned scenes. RELATED-WORK.

## Family 5 — Multi-session / multi-robot map merging, the Sim(3) lineage
- **Strasdat et al.** (RSS 2010) — Sim(3) pose graphs for monocular scale drift; THE mandatory first Sim(3) cite. Our problem is its map-to-map generalization.
- **ORB-SLAM3** (T-RO 2021, code) — Atlas merge = place recognition + Sim(3) + covisibility welding; image-covisibility-gated → structurally unavailable cross-modally. RELATED-WORK + deferred D1 baseline.
- **ORBSLAM-Atlas** (IROS 2019); **CCM-SLAM** (JFR 2019, code); **Kimera-Multi** (T-RO 2022, code); **Swarm-SLAM** (RA-L 2024, code); **collaborative SLAM survey** (Field Robotics 2022). RELATED-WORK cluster.
- **LaMAR** (ECCV 2022, code) — cross-device AR benchmark; deployment story + candidate future eval. RELATED-WORK.
- **Scale Jump-Aware PGO** (IROS 2023, 2307.12326) — unknown inter-segment scale within one mono session; Strasdat's line continued. RELATED-WORK.
- **MR.ScaleMaster** (arXiv 2604.11372, 2026, IROS submission UNVERIFIED) — Sim(3) anchor nodes for per-session scale across crowd-sourced mono maps. The most direct recent "Sim(3) between mono maps" — trajectory/anchor-level, not map-geometry-level, not cross-modal. Watch closely. RELATED-WORK.

## Family 6 — Synthetic-only / zero-shot geometric learning (§V ammunition)
- **Mayer et al.** (IJCV 2018) — LOAD-BEARING: for correspondence-style tasks, matching data statistics beats photorealism. Our claim (b) is its logical endpoint: with N×6 geometry as input, the renderer axis vanishes.
- **FlowNet** (ICCV 2015) — flying chairs → KITTI; the historical anchor of "implausible synthetic transfers for geometric tasks".
- **Depth Anything V2** (NeurIPS 2024) — replaces real labels with synthetic BECAUSE real label quality is the bottleneck = our claim (a), sharpened.
- **PC-FractalDB** (CVPR 2022, code) — procedural 3D point clouds, NO rendering, pre-trains real-scan detectors. Closest "never renders" precedent.
- **LRM-Zero/Zeroverse** (NeurIPS 2024, code) — 3D reconstruction trained on procedural primitives with zero real-world semantics.
- **FractalDB** (ACCV 2020) — formula-driven supervision origin.
- **Marigold** (CVPR 2024); **DUSt3R** (CVPR 2024, ~half synthetic training); **Infinigen** (CVPR 2023) — synthetic-heavy geometric foundation models; we take the 100%-synthetic, 0%-rendering limit.
- **SuperPoint** (CVPRW 2018) / **SOLD2** (CVPR 2021) — matching primitives learned from trivial synthetic shapes, but both needed a real-image adaptation stage that pure geometry doesn't.
- **Domain randomization** (Tobin IROS 2017) — the umbrella for our generator design.
- **GeDi** (TPAMI 2023) — invariance-by-design descriptors generalize cross-sensor; contrast with our measured σ-normalization bias (21–36% under partial overlap).
- **BUFFER-X** (ICCV 2025 Highlight, code MIT-SPARK) — zero-shot registration via test-time adaptation; the training-free complement to our synthetic-training route.
- **PointDAN** (NeurIPS 2019) — the synthetic→real failure benchmark; lets us argue the failure is a statistics mismatch our noise-calibrated generator addresses.
- **Xu et al.** (ICLR 2021 Oral) — MLP-family networks provably don't extrapolate outside training support → the THEORY cite for our scale-range coverage finding (rawgeo collapse at ~50×; coverage is the correct lever).

## Family 7 — Repetitive structure / perceptual aliasing (false-consensus support)
- **PCM** (ICRA 2018) — largest pairwise-consistent set via max clique; the named consensus method our experiment should beat. BASELINE/cite.
- **Group-k consistency** (IJRR 2024, Forsgren/Mangelson) — THE find of the sweep: the PCM authors document that pairwise-consistent-but-jointly-wrong sets exist and defeat PCM. Cite in the intro next to the false-consensus experiment.
- **Latif RRR** (IJRR 2013); **Olson max-mixtures** (IJRR 2013) — canonical aliasing-robust back-ends; both lean on an odometry backbone that map-to-map registration doesn't have → aliasing must be solved inside the solver. RELATED-WORK.
- **Torii et al.** (CVPR 2013) — repetition over-counts evidence in retrieval = false consensus in BoW form. One-line motivation cite.
- **Zach et al.** (CVPR 2008, citation-checked); **Roberts et al.** (CVPR 2011); **Heinly et al.** (ECCV 2014, code) — the SfM duplicate-structure line: whole-model/negative evidence overrules locally-consistent positive matches. Gives our whole-map G(2,4) criterion a literature home + the negative-evidence idea above.
- **Doppelgangers** (ICCV 2023 Oral, code) / **Doppelgangers++** (CVPR 2025) — learned visual disambiguation, appearance-based (unavailable cross-modally) but trending toward geometric features. RELATED-WORK.
- **Manam & Govindu** (IJCV 2025) — freshest repeated-structure disambiguation; the problem is still open. RELATED-WORK.
