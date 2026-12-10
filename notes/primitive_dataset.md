# synthetic_prim1 — a training set built only from primitives measured in our own maps

**Claim.** The synthetic training data is not hand-designed scenery. Every primitive the generator
draws, and every range it samples, was measured on our real evaluation cells, and the generated
maps reproduce the measured statistics.

- Generator: `third_party/ScalePluckerNet/prim_gen.py`
- Dataset: `dataset/synthetic_prim1_{train,valid}`, 300k + 3k pairs, on `/mnt/crucial/scalar_datasets`
- Built: 2026-10-10

## 1. What was measured
There are 295 real pairs, each a GT-aligned mono line map (the query) against a reference line map.

| domain | pairs | query | reference |
|---|---|---|---|
| indoor (ScanNet++) | 200 | Structure-PLP-SLAM | Faro mesh creases |
| outdoor (Oxford Spires) | 60 | SLAM / SfM+LSD | TLS-scan and LiDAR-depth edges |
| space (SISIFOS satellites) | 35 | SLAM / SfM+LSD | CAD edges and simulated flash LiDAR |

Tools, all in `research/primitives/`:
- `collect_cells.py` puts every cell in one cache (`evaluation/primitive_stats/cells.pkl`);
- `prim_census.py` does the structure census (direction families, Manhattan frame, RANSAC planes, parallel arrays, grids, corners, arcs, clutter);
- `range_noise.py` measures dimensionless ranges and noise;
- `validate_gen.py` runs the same measurements on generated pairs.

All quantities are relative to the map's extent, so the generator is scale-free.

## 2. Structure census: which primitives exist (medians, query | reference)
| | indoor | outdoor | space |
|---|---|---|---|
| within 10° of a Manhattan frame | .31 \| .46 | .38 \| .72 | .43 \| .29 |
| on a RANSAC plane (planes per map) | .32 (6) \| .45 (8) | .68 (7) \| .79 (9) | .60 (7) \| .39 (5) |
| plane pairs orthogonal or parallel (ref) | .94 | .87 | .72 |
| in a coplanar parallel array (≥ 3 lines) | .33 \| .36 | .46 \| .65 | .84 \| .47 |
| … with **even** spacing | .003 \| .008 | .005 \| .016 | .006 \| .014 |
| right-angle junction at ≥ 1 end | .59 \| .44 | .75 \| .71 | .61 \| .65 |
| polyline arcs (curves) | .003 \| .000 | .009 \| .008 | .011 \| .000 |
| clutter (no direction family, no plane) | .37 \| .25 | .17 \| .04 | .11 \| .28 |

**What gets matched.** Ground-truth correspondences are 2–3× enriched in Manhattan, array and grid lines. Clutter is depleted to 0.04–0.45×.

**Spacing.** Array gaps are irregular everywhere: the coefficient of variation is 0.8–0.9, i.e. exponential-like gaps.

**Primitive set (4).**
1. Orthogonal planar shell: 5–9 planes, normals on 3 axes.
2. Irregularly spaced coplanar parallel arrays.
3. Rectangles, and frames around arrays.
4. Per-side clutter, never shared.

**Dropped.** Curves (under 1.5% everywhere), periodic arrays (under 2%), and long isolated lines (marginal; they're covered by the length tail).

## 3. Ranges and noise (p10 / p50 / p90)
| | indoor | outdoor | space | **generator range** |
|---|---|---|---|---|
| ref/query size ratio | .17/.32/.95 | 1.0/1.0/2.3 | .29/.54/3.7 | 0.15–4 |
| query line length / extent | .035/.055/.071 | .011/.032/.063 | .19/.41/.95 | median 0.012–0.3 |
| query partner fraction | .09/.15/.20 | .011/.029/.080 | .018/.10/.31 | 0.01–0.35 |
| reference partner fraction | .10/.22/.34 | .007/.015/.043 | .015/.038/.12 | 0.007–0.35 |
| shared-region locality | .49/.64/.76 | .12/.36/.59 | .57/.90/1.2 | window 0.12–1.0 |
| query fragments per matched line | 1.7/2.0/2.6 | 1.2/1.4/2.0 | 1.5/3.7/7.2 | λ 1.2–5, cap 8 |
| direction error (°) | 2.7/10/18 | 0.8/4.3/14 | 1.0/4.6/14 | median 1–10, cap 25 |
| offset / ref parallel spacing | .23/.75/1.9 | .48/1.4/2.7 | .50/1.3/3.2 | median 0.15–2.0 |
| clutter share (query, ref) | .38, .25 | .17, .04 | .11, .28 | 0.10–0.40, 0.03–0.45 |

## 4. Validation: generated vs real
I generated 300 pairs and measured them with the same tools.

**Every synthetic median falls inside the pooled real p10–p90, for all 22 statistics** (`evaluation/primitive_stats/validate_gen.json`). Selected rows, p10/p50/p90:

| | real (pooled p10–p90) | synthetic |
|---|---|---|
| query Manhattan | .20–.53 | .25/.53/.68 |
| query in arrays | .24–.90 | .30/.54/.70 |
| query clutter | .06–.49 | .18/.31/.57 |
| reference on planes | .21–.87 | .42/.69/.90 |
| reference corners | .26–.83 | .10/.39/.71 |
| partner offset / spacing | .23–3.2 | .40/1.6/6.3 |
| fragments | 1.2–7.2 | 1.2/1.8/3.2 |

**Fixes made during validation, each one a mismatch the census caught:**
1. In small submap windows, query clutter filled the gap left by too few structured lines (query clutter .56 vs ≤ .49). The fix makes the scene dense enough to fill the window.
2. Only one side was fragmented (fragments 1.0). Both sides are now fragmented, with overlap matching.
3. Offset noise was scaled by array spacing instead of the measured parallel spacing (offset ratio 3.8).
4. In-plane jitter of 2–8° made queries too Manhattan (.61). It is now 5–15°.

## 5. Differences from fullrange_gen (the previous generator)
- **Primitives:** the previous generator used rooms, boxes and stairs/roofs. This one uses only the 4 measured primitives.
- **Noise ceiling:** the previous offset noise was capped at 1.0× spacing, but real data reaches about 3×.
- **Fragments:** the previous cap of 4 per line fell below the space p90 of 7.
- **Spacing:** array spacing is irregular, as measured.
- **Unchanged:** NOPOSE (the matcher is exactly Sim(3)-invariant) and the output format (plucker1 = reference, plucker2 = query, `[m; d]`).

## 6. v93 result and synthetic_prim2 (2026-10-12)
**v93_prim (trained on prim1) lost indoors.** On ScanNet++ (810 pairs), strict / rot<5 / median rotation error, all with the current solver at its shipped settings and 11 seeds (`evaluation/eval_matchers_real.json`):

| model | strict | rot<5 | median rot error |
|---|---|---|---|
| v93_prim | 161 | 260 | 91° |
| v91_cos | 291 | 389 | 6.1° |
| v89 | 319 | 404 | 5.0° |

All three matchers essentially fail on the Spires and space cells.

**Diagnosis** (`tools/diagnose_v93.py`):
- **The matcher is the failure.** Geometric precision of the top-300 correspondences is 3.0% for v93 vs 4.7% for v89.
- **prim1's inlier fraction is too low:** 9.9%, vs simple1 42% and real indoor (15% of query lines / 22% of reference lines).
- **Training configuration was not the cause:** it was identical to v91 apart from the data.
- **Cause:** every knob was sampled from the envelope POOLED over three domains, so most pairs landed in the outdoor/space regime, where nothing registers.

**synthetic_prim2.** Each pair draws ONE domain (60% indoor / 20% outdoor / 20% space) and samples that domain's own measured p10–p90. Structural knobs are also per domain:
- query coverage (a mono line covers part of the true edge);
- structural jitter;
- dominant array axis;
- rectangle share;
- array framing;
- endpoint anchoring.

The indoor overlap knobs are centred on the real medians, because sampling at the measured edges gave too few correspondences (19% of the smaller map vs 45% real).

**Validation is per domain** (each synthetic domain against its OWN real domain; `evaluation/primitive_stats/validate_gen_prim2.json`):
- **In range:** every overlap, size, locality, fragment and noise statistic.
- **11 structural residuals:** indoor query corners .20 (real ≥ .42), indoor reference grids .38 (≤ .35), outdoor reference planarity .90 (≤ .87), indoor query arrays .22 (≥ .24), and some near-edge length and Manhattan stats.

Indoor query corners are a modelling limit: a shortened mono line keeps the shared end only part of the time.

**Tried and rejected:** making primitive 1 a box shell with crease edges. v89's synthetic-indoor precision dropped from 1.17% to 0.47%.

**Learnability check before training:**
- On synthetic indoor pairs, v93 reaches 6.0% exact-index P@300.
- v89 reaches 1.2% there, against 6.5% on real ScanNet++ by the same metric.
- **This is a partial pass.** The data is learnable, but a structural difference that v89 is sensitive to remains.

**Next:** v94_prim2 (`launch_v94_prim2.sh`) trains with exactly v93's recipe; only the data differs.
