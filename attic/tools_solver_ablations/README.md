# Retired solver-ablation harnesses (moved 2026-08-21)

These drove the solver A/Bs whose conclusions are now frozen into
`lib/sim3_solver.py` (see its "TESTED AND REJECTED" list) and the root
CLAUDE.md. They are kept for provenance, not for use: each one exercises a
switch that no longer exists in the library, so they will raise on import or
on the first call.

| file | what it measured | verdict |
|---|---|---|
| `cmp_init.py`, `cmp_res2.py` | sign handling: hemi / 2sign / res / res2 / resa | 2sign shipped; resa validated but a wash |
| `test_norm_sign_v27.py` | alpha normalization on/off/matcher-frame x sign x prop-vs-count | alpha kept; count shipped |
| `test_swap_frame.py` | solve reference->query and invert | within noise; normal frame kept |
| `sim3_solver_new.py` | staging copy of the Grass-2L port | superseded by lib |
| `gralt_solver.py` | standalone alternating-solver impl + online profile | superseded by lib |
| `solver_signsearch.py` | exhaustive sign search | superseded by 2sign |
| `eval_unified_shipped.py` | eval for the retired 3-line `solve_sim3_unified` | superseded by tools/full_results.py |
| `eval_ransac_hypogen.py` | one-SVD joint (R,t,s) hypothesis generator | rejected (lever-arm noise) |
| `eval_sim3_table.py` | the big 2L/3L x sign x solver x score sweep table | conclusions frozen |
| `g24_legacy.py` | legacy G(2,4) tau-ladder counter + Cauchy FD refine | both rejected |

To run any of them, restore the matching library revision from git history.

## Second batch (same move): superseded solver studies

`eval_ts_*.py` (the 2026-08-13 decoupled (t,s) study), `eval_joint_refine.py`,
`eval_unified_refine.py`, `tune_g24_unified.py`, `tune_unified_refine.py`
(retired unified-solver sweeps), `test_3line_sign.py`, `test_g24_prefilter.py`,
`test_hemi_vs_geom.py`, `diag_hemisphere_sign.py` (sign / prefilter studies —
conclusions in CLAUDE.md §1), `bench_rotation_solver.py`, `eval_rot_stricter.py`
(rotation-stage studies; the separate rotation stage no longer exists).
None of these is imported by any live tool.

## Third batch: callers of the removed `solve_sim3_unified` alias

`eval_kitti_matcher_gt.py`, `eval_kitti_submap_shipped.py`, `bench_sim3_solver.py`.
The compat alias was deleted 2026-08-21 (it silently swallowed legacy kwargs),
so these no longer import. Nothing depends on them.

NOTE `eval_kitti_sim3solver.py`, `eval_kitti_submap.py` and
`eval_kitti_registration.py` stay in `tools/` despite stale CLI paths: they are
imported as LIBRARIES (GT-alignment helpers) by `cache_matcher.py` and
`build_kitti_submap_gt_corr.py`.
