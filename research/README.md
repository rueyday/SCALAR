# research/ — training, analyses and studies

Not needed to reproduce the paper's tables (that is [`baselines/`](../baselines/README.md) on the cells from
[`data_prep/`](../data_prep/README.md)). This is the working record behind the method and the data decisions.

| folder | what |
|---|---|
| `fullrange_sp/` | matcher training runs (`v1xx_*.sh` launchers; the trainer and the synthetic generator live in `third_party/ScalePluckerNet`), synthetic-vs-real calibration (`calib_synth.py`), per-factor synthetic diagnostics (`factor_diag.py`), cached-forward solver sweeps (`solver_sweep.py`), evaluation chains |
| `pluckernet/` | ScalePluckerNet trained and evaluated on PlueckerNet's Semantic3D data (encoder A/B chains, `eval_sem3d.py`) |
| `primitives/` | primitive census of the real cells and generator validation |
| `viz/` | paper figures (teaser, qualitative grids) |
| `studies/` | one-off studies: GT-correspondence oracle (`oracle_cap.py`), reference-extraction studies (`scannetpp_ref_study.py`, `scannetpp_ext_lines.py`, `plane_lines.py`), RGB-D line-map comparisons (`rgbd_linemap_bench.py`, `isdf_scannetpp.py`, `da3_depth_scannetpp.py`), rejected reference variants (`space/cad_render_lines.py`, `space/flash_lines_v2.py`, `outdoor/ref_lines_v2.py`), the SfM front-end era (`space/run_sfm_frontend.py`, `space/sfm_poses.py`, `outdoor/run_sfm_v2.sh`), W&B backfill, resource guard |

Known stale: `fullrange_sp/context_auc.py` (imports a module that no longer exists), `studies/build_pairs_caches.sh`
(calls the deleted KITTI-era baseline harness), `studies/isdf_scannetpp.py` (its depth loader lived in the deleted
`attic/`).
