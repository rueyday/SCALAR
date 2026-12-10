#!/bin/bash
# Rebuilt Oxford Spires cell (2026-11-03, data_prep/outdoor/spires_cell_rebuild.md: 77 submap + 20 full, SLAM-only, GT-pose rule):
# v114 best/last, v113 best/last, v102 -- forward (raw, cap 5000, top-1000) + one 11-seed solver run, same 3 configs as
# research/fullrange_sp/runs/eval_v114.sh.
#   systemd-run --user --unit=spires-eval -p MemoryMax=24G -p OOMPolicy=continue --working-directory=$PWD bash research/fullrange_sp/runs/eval_spires_rebuilt.sh
set -u
R=$(cd "$(dirname "$0")/../../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
S=third_party/ScalePluckerNet/output; E=evaluation/fullrange_sp/solver_sweep; C=evaluation/fwd_cache_spires97_v114_v113_v102.pkl
log() { echo "[$(date +%T)] $*"; }
if [ ! -s $C ]; then
  log "forward: Spires (rebuilt)"
  CELLS=spires python research/fullrange_sp/solver_sweep.py forward \
    --ckpt v114_best=$S/synthetic_fsp8/v114_fsp8_ext250/best_val_checkpoint.pth \
    --ckpt v114_last=$S/synthetic_fsp8/v114_fsp8_ext250/checkpoint.pth \
    --ckpt v113_best=$S/synthetic_fsp8/v113_fsp8/best_val_checkpoint.pth \
    --ckpt v113_last=$S/synthetic_fsp8/v113_fsp8/checkpoint.pth \
    --ckpt v102=$S/synthetic_fsp5q8k/v102_fsp5q8k_live/best_val_checkpoint.pth --cache $C || exit 1
fi
CFG="topk=300,nsamp=3000,proj_thresh=1.984,skew_min=0.3 topk=600,nsamp=3000,proj_thresh=1.984,skew_min=0.3 topk=600,nsamp=8000,proj_thresh=1.984,skew_min=0.3"
log "solver 11 seeds"
python research/fullrange_sp/solver_sweep.py sweep --cache $C --seeds 11 --procs 8 --configs $CFG \
  --out $E/spires97_confirm11.json || exit 1
log "== all done"
