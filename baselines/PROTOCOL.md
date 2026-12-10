# Baseline protocol for the paper tables (2026-09-10)

Everything a reviewer would want to check about how the comparison methods were
run, and every measurement that justifies a choice. Numbers here are measured,
not assumed.

## 1. The three cells

| cell | n | query | reference | GT rotation range |
|---|---|---|---|---|
| ScanNet++ (indoor) | 29 | Structure-PLP-SLAM mono line map | Faro-mesh dihedral crease edges | 90–177° (median 112) |
| KITTI full map (outdoor) | 5 | `*_mono_best.db` mono line map | `lidarv3` LiDAR lines | 0.6–6.2° |
| KITTI submap (partial overlap) | 14 | quarter of the mono map | full LiDAR map | 0.2–6.9° |

NCLT was dropped (user decision): every checkpoint scores 0.00% P@200 there
against a 0.0078% chance baseline while the same checkpoint self-matches at 100%
on the same geometry — a cross-population limitation, not a benchmark cell.

Success = `e_R < 5°` AND `e_s < 10%`.

## 2. Ground truth, and what it is worth

**There is no non-trajectory GT for a monocular map.** The map's frame is defined
only by its own poses; fitting it to the reference map instead would be circular.
So the GT Sim(3) is estimated from GT camera poses, and its error is charged to
the methods. That error was measured and reduced, not assumed away.

Disagreement between the GT Sim(3) and a Sim(3) refitted on the GT line
correspondences (i.e. what the MAP says):

| GT estimator | ScanNet++ rot med | p90 | correspondences |
|---|---|---|---|
| Umeyama on keyframe CENTRES (was) | 3.10° | 8.32° | 116 |
| **rotation-aware (shipped)** | **2.46°** | **5.93°** | **127** |

The rotation-aware estimator takes rotation from a chordal Procrustes on the
keyframe ORIENTATIONS — independent ground truth that a centres-only fit
discards — then scale and translation from the centres. On a short, often
near-planar centre track the orientations constrain rotation far better.

**Quote the floor with the table**: ~2.5° on ScanNet++, 0.28° on KITTI full,
1.25° on KITTI submap. On ScanNet++ that is half the 5° success gate, so `<5°`
there is not a clean measurement and should not be read as one.

## 3. What each method is allowed to see

The paper's problem is CROSS-MODAL REGISTRATION; lines are only OUR approach.
Point-cloud methods therefore get REAL point clouds, never our line maps reduced
to points — points sampled along a 1-D segment are collinear by construction,
which makes FPFH's normals and histograms near-degenerate for a reason that has
nothing to do with the method.

  query clouds      SLAM ORB map points: 2–8k (ScanNet++), 466–4453 (KITTI)
  reference clouds  Faro mesh 120k–980k; velodyne accumulated at GT poses 434k–1.27M
  submap query      cropped to the quarter's line bounding box, so the point
                    method sees the same spatial extent the line method does

`teaser_fpfh_points` was added for this; the older `teaser_fpfh_sim3` samples
along segments and must not be used when real clouds exist.

## 4. Tuning: deliberately asymmetric, in the baselines' favour

Ours is tuned per benchmark, so quoting baselines at library defaults would be
rigged. Every baseline is swept per cell and reported at its OWN BEST config for
that cell. Three of those sweeps changed the answer materially:

**ICP initialisation — the big one.** Both ICPs hard-coded `R = identity`, but
ScanNet++ runs at 90–177° true rotation, so they were being measured on their
initialisation rather than their method. Multi-start over SO(3) (24 octahedral
rotations first — axis-aligned flips dominate SLAM-vs-world frame differences —
then deterministic random ones; screened at 8 iterations, best 3 refined; chosen
by DATA FIT, never by GT):

| 3D point ICP, ScanNet++ | rot med | <5 of 10 |
|---|---|---|
| identity init | 122.97° | 0 |
| multi-start 24 | 119.32° | 2 |
| multi-start 60 | 92.80° | 2 |
| **oracle init (started at GT)** | **1.76°** | **7** |

So ICP is not incapable here: from a good start it solves 7/10 to 1.76°. What it
cannot do is find the basin. **Report the oracle-init row [U] as an explicit
upper bound** — it is what makes the cold-start rows interpretable, and it says
the gap is GLOBAL SEARCH, which is the paper's claim.

**TEASER++ (fed) correspondence count.** Its scale stage builds a max-clique over
TIM ratios; the full top-200 (mostly outliers here) yields an EMPTY clique. Pool
size, not noise bound, is the binding constraint:

| topk | returns (of 48) |
|---|---|
| 200 | 1–9 |
| 50 | 10–19 |
| **25** | **30–32** |

Noise bound was swept 0.05–0.6 and does not rescue topk=200. Reporting TEASER at
topk=200 would have understated it ~30×.

**PlueckerNet-SE3 needs its own loader.** It is a different network with the
OPPOSITE channel order (`[d; m]`; ours is `[m; d]`), its own config, and a
CUDA-only graph op. Loading it through our `load_network` builds OUR
architecture and leaves 12 tensors randomly initialised.

## 5. Two flags that must survive into the paper

> **2026-11-06: LiDAR-VGGT is no longer a baseline** (Ruey: not applicable -- it needs a shared LiDAR-inertial
> trajectory and a same-extent prior that cross-modal map pairs do not have). Its rows below are history.
> **Bartoli + PN is dropped too** (Ruey 2026-11-06): PlueckerNet gets a separate argument, not a baseline row.
> **The [U] oracle-init ICP row is gone** (ditched 2026-09-16 in the content bank; Ruey 2026-11-06: "too unfair, doesn't
> mean anything"). Only the GT-free ICP-basin perturbation numbers survive.
> **TEASER++ (fed) is dropped** (Ruey 2026-11-06): midpoints of matched segments are not corresponding points;
> TEASER++ with its own FPFH features on the real clouds is the point-based baseline.

**[F] same-extent assumption — flagged, not ranked.** LiDAR-VGGT's regulariser is
`s0 = D_r/D_q`; both ICPs initialise scale from the extent ratio. MEASURED, that
prior ALONE lands inside the 10% scale gate on:

| cell | prior within 10% of s_gt |
|---|---|
| ScanNet++ | 45% of pairs |
| KITTI full | 40% of pairs |
| KITTI submap | **0%** |

So on the full-overlap cells these methods start at the answer, and their
collapse on submaps (LiDAR-VGGT 0/14, 73.6°) is the assumption failing, not the
system. This contrast is a result in itself: it separates registration from
extent leakage.

**[U] oracle-init — an upper bound, not a competitor.** Consumes the GT pose.

## 6. Reporting rules that prevent flattering a baseline

* **Count failures, never drop them.** A method returning nothing (exception,
  scale 0, non-finite) has FAILED that pair. Successes are counted out of
  ATTEMPTED and `ret = returned/attempted` is printed. Dropping non-returns and
  taking the median over survivors is survivorship bias — TEASER at topk=200
  returned on 1 of 48 pairs, so its "median" would have been one lucky scene.
* Medians and means are over RETURNED pairs, which flatters a method with low
  `ret`. Read `ret` and the medians together.
* Correspondence-fed methods all consume the SAME cached top-K, so Ours vs
  Bartoli+SPN isolates the SOLVER and SPN vs PN isolates the MATCHER.

## 7. Harness bugs found while building this (all fixed)

Recording these because each would have produced a wrong published number:
1. `run_lidarvggt` passed two INDEPENDENT random point subsets instead of
   correspondences → 0/29 and 144° median; with real correspondences, 13/29.
2. PlueckerNet loaded through our `load_network` (§4) — caught by the
   missing-weights guard.
3. Failures silently dropped (§6).
4. The GT-correspondence gate is ABSOLUTE and must track scene size
   (0.15 m ScanNet++, 5 m KITTI); at 0.5 m the whole KITTI cell vanished.
5. Map subsampling to the line cap must be BY LENGTH, never random.

Tools: `tools/baseline_tables.py` (sweep), `tools/render_baseline_tables.py`
(tables), `tools/cache_baseline_corr.py` (matcher correspondences),
`tools/build_cell_pointclouds.py` (clouds), `tools/measure_cell_regimes.py`
(the regime ranges quoted above).

## 8. Results (complete, 2026-09-10) — `evaluation/FINAL_TABLES.txt`

Regenerate with `python tools/render_baseline_tables.py`.

**ScanNet++ (n=29): ours wins outright.** Ours(v69) 14 `<5` / 19 `<10` / 4.41°,
ahead of the best unflagged baseline (Bartoli+SPN, 9) and of flagged LiDAR-VGGT
(13, which starts inside the scale gate on 45% of pairs). **KITTI full (n=5):**
ours 4/5, but one pair ahead of the flagged rows — do not lean on n=5.
**KITTI submap (n=14): the weak cell.** Ours(v69) 1/14 at 15.17°; v73 cuts that
to **5.89°**, the best rotation median of any UNFLAGGED method there.

**Multi-start rescues point ICP but NOT line ICP.** Point ICP 0 → 6 `<5` on
ScanNet++ with 60 starts; line ICP stays at 0 and its best config remains
`starts=1`. Its oracle-init ceiling is only 4/29 (vs point ICP's 23/29) with
scale error stuck at 25% from a perfect start. So naive line ICP has a
REPRESENTATIONAL limit distinct from the global-search limit both ICPs share:
crease-edge lines and mono-SLAM lines do not put their endpoints in comparable
places, so 6-D Plücker association keeps pairing the wrong lines. Worth keeping
separate from the initialisation argument — our method uses the same line
representation and does not suffer this.

**Two numbers to quote together whenever the LiDAR-VGGT row appears**: 13/29 on
ScanNet++ and 0/14 on submaps. Same method; the difference is entirely whether
the extent prior holds (45% of pairs vs 0%).

**Caveats that must travel with the tables.** (a) ScanNet++ GT rotation floor is
2.46° against a 5° gate, so roughly half our 4.41° median there is GT noise.
(b) Ours' best ScanNet++ config is `tau=9.0, topk=1000`, far from the shipped
default — per-cell tuning, the same courtesy the baselines got, but state it.
(c) KITTI full is n=5.
