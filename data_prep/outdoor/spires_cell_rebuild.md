# Oxford Spires cell: rebuild under the ScanNet++ / space rules

Plan agreed with Ruey on 2026-11-03 ("I want to use as many scenes for outdoor as possible from this paper"). It runs
after v114 finishes training: the TLS loading in the reference and GT steps needs the RAM that v114's 48G unit holds.
Status: **DONE 2026-11-03 21:38** (unit `spires-rebuild`, `data_prep/outdoor/rebuild_cell.sh`, log
`test_data/spires/rebuild.log`; old sets backed up in `test_data/spires/_bak_2026-11-03/`).

Result: **77 submaps + 20 full walks = 97 usable units** (old cell 55 + 16), all 20 walks, Structure-PLP-SLAM only.
- Map sources: 85 stock, 10 easyinit, 1 lowtex, 1 retry. Not usable (no valid GT pose under any config):
  blenheim-palace-03__q1 (no TLS-anchored frame in that time range), blenheim-palace-04__q1, christ-church-06__q3.
- Per walk: 4 submaps + full for 18 walks; blenheim-palace-03/04 3 submaps + full.
- Parity: no old pair dropped; 67 of the 71 old pairs have a new query map (the old cell used SfM maps for 76 of
  85 units: sfm_lsd 67, sfm2 9, slam 9); 4 old submaps are byte-identical in the query.
- Median raw GT correspondences: submap 38, full 16 (the old SfM maps were denser).
- Incident: an empty gt_tum.txt (blenheim-palace-03__q1) crashed `pipeline.py slam` and cancelled 3 queued
  units; fixed in `align_to_gt` (< 10 GT poses -> None) and the 4 units re-run with stock SLAM. A stale October
  file for christ-church-06__q3 (pipeline writes no file for unusable units) was removed from the live sets
  (identical copy in the backup).
- First evaluation (11 seeds, `research/fullrange_sp/eval_spires_rebuilt.sh` ->
  `evaluation/fullrange_sp/solver_sweep/spires97_confirm11.json`): strict 0-4 of 77 submaps and 0-1 of 20 full for
  every model and solver config; rot<5 submap 9-12 (fsp8 models) vs 6-8 (v102); median rotation error ~175 deg
  (flips dominate). Still matcher-bound.

Code: `data_prep/outdoor/pipeline.py`
- `pairs --frontend best` = SPLP fallback order + `pose_valid`; `tuned`; quarters cut by time.
- `data_prep/outdoor/make_gt.py` writes `gt-tum-ours-kf.txt` / `gt-tum-ours-icp.txt`.
- `data_prep/outdoor/spires_to_tum.py` writes GT only for the TLS-anchored frames.
- `data_prep/common/recap_pairs.py` has no correspondence gate for spires.

Dry run on the existing maps (read-only): 77 of the 85 current units already have a stock SPLP map with a valid GT
pose. The old cell used SfM maps for most units; those go away.

Alignment: the GT alignment stays the Spires camera-centre fit. Rotation-aware fitting loses outdoors to the
camera-base calibration tilt (memory `project_outdoor_oxford_spires`). The orientation residual is measured under
the centre fit.

## Goal
Use every Oxford Spires sequence that can have a metric reference, under the same rules as the other two cells:
- ScanNet++: `data_prep/indoor/build_scannetpp_pairs_gt.py`
- space: `data_prep/space/build_pairs.py`

## What the dataset allows (HF `ori-drs/oxford_spires_dataset`, checked 2026-11-03)
The dataset has 24 sequences. TLS maps (`ground_truth_map/`) exist for keble-college, observatory-quarter,
blenheim-palace, christ-church, bodleian-library and hb-allen-centre. hb-allen-centre has no sequence.

| walks | GT | count | state before the rebuild |
|---|---|---|---|
| keble 02-05, observatory 01-02, blenheim 01/02/05, christ-church 02/03/05, bodleian 02 | official `gt-tum.txt` | 13 | in the cell |
| bodleian 01, christ-church 01/04/06 | ours (`data_prep/outdoor/make_gt.py`: VILENS scans -> TLS ICP); the official christ-church-01 GT was withdrawn on 2026-05-09 for an offset | 4 | in the cell |
| keble 01, blenheim 03, blenheim 04 | ours, but only 42-49% of keyframes ICP-fit the TLS map, because the walks leave the scanned area (the paper excludes them from localisation for this reason) | 3 | **excluded**: the whole-walk gate failed |
| new-college 01-04 | none: there is no TLS map of New College | 4 | impossible |

The maximum is therefore **20 walks** at 5 sites.

## Rules (identical to ScanNet++ / space)
1. **Units.** Each walk gives:
   - its time quarters (`__q0..q3`), each a submap against the whole walk's TLS reference;
   - the full walk against the same reference.
2. **Query maps: Structure-PLP-SLAM only.**
   - Order: the stock config (the tuned outdoor `SPLP_LINEFIX` variant already in use), then tuned fallback runs
     (easyinit / lowtex / retry, up to 3 tries each), as `data_prep/space/run_mono_variants.py` does.
   - The SfM front-ends (`sfm_lsd`, `sfm2`) and the "best" selection by lines within 10 cm of the TLS surface are
     **dropped**: no reference-based map selection anywhere.
3. **Validity = GT pose only.** These are the ScanNet++ thresholds:
   - ≥ 10 keyframes matched to GT;
   - median keyframe-orientation residual ≤ 10°;
   - median centre error ≤ 10% of the GT trajectory extent;
   - ≥ 1 line.

   The `MIN_CORR = 12` correspondence gate and the absolute `MAX_ATE = 0.5 m` screen are **dropped**.
4. **GT per segment, not per walk.**
   - Walks with our GT keep only the frames whose GT pose comes from a per-keyframe ICP that fits the TLS map (the
     fitness threshold make_gt already uses, 0.3).
   - A unit (quarter or full walk) gets GT only for those frames, and it is valid only if the rule in 3 holds on them.
   - This lets keble 01 / blenheim 03-04 contribute the segments recorded inside the TLS map.
   - make_gt is re-run to save per-keyframe fitness. It currently stores only the median and the ok fraction.
5. **Line protocol unchanged.** Raw segments; uniform 5000 per map at evaluation (`PROTOCOL=raw`, `PAIRS_TAG=all`).

## Steps
1. Back up the current pair sets to `test_data/spires/_bak_2026-11-03/`:
   `pairs`, `pairs_best`, `pairs_best_cap4000`, `pairs_best_cap4000_all`, plus the index files.
2. `make_gt.py`:
   - record per-keyframe ICP fitness;
   - write a per-frame validity mask next to `gt-tum-ours.txt`;
   - re-run on the 7 walks without official GT.
3. Build the TUM sequences and quarters for keble 01 / blenheim 03-04 (`spires_to_tum.py`; images are already on
   the internal drive). For the other walks, restore the cam0 tars from `/mnt/crucial/oxford_spires_archive/` one at
   a time, and only if SLAM must be re-run.
4. Stock SPLP maps for every unit without one.
5. TLS references for the 3 new walks (`pipeline.py refs`; TLS loading in tiles).
6. Pairs pass 1 (SLAM only, GT-pose rule).
7. Tuned SPLP runs on the units that fail.
8. Pairs pass 2, then `recap_pairs.py --rule all --domains spires`.
9. Report:
   - counts per cell and per walk;
   - parity against the backed-up 55 + 16;
   - which old pairs changed and why (SfM map replaced, gate dropped).

   Then update CLAUDE.md §3 and memory.

## Resource rules
- Every heavy step runs in `systemd-run --user -p MemoryMax=... -p OOMPolicy=continue`.
- Caps must sum below 62 GB.
- TLS loading stays tiled (it once took cgroup memory pressure to 49%).
- Never write frames to `/mnt/crucial` (exFAT).
- Delete restored images after their SLAM run (43 GB free on the system disk on 2026-11-03).
- Stale downstream numbers: the v102 Spires baseline, the GT-oracle tables in CLAUDE.md §3, and
  `evaluation/fullrange_sp/solver_sweep/v113_*` are all on the old set and must be re-run.
