#!/usr/bin/env bash
# v129 (2026-11-14, Ruey: "train one from scratch with normal learning rate"): lean encoder K 8 (~/spn-f8, tag ordinal_f8) FROM SCRATCH on
# synthetic_fsp11, train.py defaults (peak LR 5e-4, cosine -> 1e-6, 200 epochs x 32000 pairs), cap 4000 = v127 with the default LR
# (v127's 1e-3 peak grew a layer-0 attention-logit outlier, evaluation/v127_instability/). Resumes from its own checkpoint.pth if restarted.
# NEVER edit this file while unit v129 runs it.
#   systemd-run --user --unit v129 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v129_fsp11_f8.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-f8
NAME=v129_fsp11_f8
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$SPN/output/synthetic_fsp11/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on synthetic_fsp11 $RESUME"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --lr 5e-4 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
