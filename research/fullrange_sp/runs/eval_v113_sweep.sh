#!/bin/bash
# v113 (stopped ep182) vs v102: solver DEFAULT sweep on every real cell (Ruey 2026-11-02: "launch an evaluation with solver
# tuning on our new model").  Raw protocol, cap 5000, top-1000 cached correspondences; the solver algorithm is frozen,
# only its defaults vary.  ScanNet++ forward cache from 2026-11-01 (same code, same checkpoints) is reused.
#   systemd-run --user --unit=v113-sweep -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/eval_v113_sweep.sh
set -u
R=$(cd "$(dirname "$0")/../../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
S=third_party/ScalePluckerNet/output; E=evaluation/fullrange_sp/solver_sweep
mkdir -p $E
C_SN=evaluation/fwd_cache_scannetpp948_v113_v102.pkl
C_OT=evaluation/fwd_cache_space157_spires_v113_v102.pkl
log() { echo "[$(date +%T)] $*"; }
if [ ! -s $C_OT ]; then
  log "forward: space (4 passes) + Spires"
  CELLS=space,spires python research/fullrange_sp/solver_sweep.py forward \
    --ckpt v113_best=$S/synthetic_fsp8/v113_fsp8/best_val_checkpoint.pth \
    --ckpt v113_last=$S/synthetic_fsp8/v113_fsp8/checkpoint.pth \
    --ckpt v102=$S/synthetic_fsp5q8k/v102_fsp5q8k_live/best_val_checkpoint.pth --cache $C_OT || exit 1
fi
GRID="topk=300,600,1000 nsamp=3000,8000 proj_thresh=1.95,1.984,1.99 skew_min=0.2,0.3,0.5"
for c in sn:$C_SN ot:$C_OT; do
  tag=${c%%:*}; f=${c#*:}
  log "sweep $tag"
  python research/fullrange_sp/solver_sweep.py sweep --cache $f --seeds 3 --procs 12 --grid $GRID \
    --out $E/v113_sweep_$tag.json || exit 1
done
log "== all done"
