# attic/tools_stale_registerapi — moved 2026-08-14

One-off study/eval tools that call APIs REMOVED from
`third_party/ScalePluckerNet/lib/sim3_solver.py` in the 2026-08-14 rewrite
(1855 → 251 lines): `Sim3Solver.register()`, `grass_ransac_rotation`,
`ransac_sim3`, `solve_rotation_l2/l1`, `refine_sim3`. They crash against the
current lib. Their conclusions are recorded in the root `CLAUDE.md` (§1
history, §3) and the `scratchpad_*.txt` result logs.

To re-run any of them, restore the old lib first:

    git -C third_party/ScalePluckerNet show HEAD:lib/sim3_solver.py > /tmp/old_sim3_solver.py
    # then point the tool at it (or temporarily swap the file back in)

Moved here (from tools/):
- Two-stage shipped path (retired 2026-08-14): eval_7scenes_shipped.py,
  eval_kitti_shipped.py, tune_7scenes.py, eval_cmp_shipped.py
- Unified-vs-two-stage study: cmp_unified_solver.py (result:
  scratchpad_unified_solver_cmp.txt)
- Rotation-stage studies: cache_rotations.py, eval_rot_dyn_cmp.py,
  eval_rot_dynrefit_cmp.py, eval_rot_metric_cmp.py, eval_rot_refit_cmp.py,
  eval_rotation_gtcorr.py
- Old register()-based evals: eval_all_scenes.py, eval_kitti_cached.py,
  eval_noisy_corr.py, eval_sim3_global.py, eval_sim3_register.py
- Superseded per-dataset cache scripts (replaced by tools/cache_matcher.py):
  cache_7scenes_matcher.py, cache_kitti_matcher.py, cache_kitti_matcher_v2.py

NOT moved (still in tools/ although broken, because they are paper/benchmark
harnesses to be revived, or live modules other tools import from):
bench_sim3_solver.py, eval_registration_gt.py, eval_kitti_sim3solver.py,
eval_kitti_registration.py, eval_kitti_submap.py, eval_kitti_submap_shipped.py,
baselines/run_grid.py, baselines/solvers.py.
