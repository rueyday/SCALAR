#!/usr/bin/env bash
# v128 (2026-11-13, Ruey: "Is it because of the training rate too high, can you make another attempt with v127's best"): v127 peaked at fsp11 val
# 41.05 @ep150 then destabilised (val and train loss both worsening at LR ~1.4e-4 of its 1e-3-peak cosine). v128 continues from v127's best_val
# (ep150, full trainer state) with the cosine RESCALED to a 5e-4 peak (rescale_cosine.py; LR 7.3e-5 at ep151 -> 1e-6 at 200 = v123's curve):
# only the LR differs from v127's own continuation. Code ~/spn-f8, synthetic_fsp11, cap 4000, P-cores.
# Resumes from its own checkpoint.pth if restarted. NEVER edit this file while unit v128 runs it.
#   systemd-run --user --unit v128 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v128_from127_lr5e4.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-f8
NAME=v128_fsp11_f8_from127_lr5e4
PY=~/miniconda3/envs/torch5090/bin/python
DIR=$SPN/output/synthetic_fsp11/$NAME
cd "$SPN"; mkdir -p "$DIR"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$DIR/checkpoint.pth
if [ ! -f "$CK" ]; then
  [ -f "$DIR/best_val_checkpoint.pth" ] || cp "$R/evaluation/v123_mid/v127_best.pth" "$DIR/best_val_checkpoint.pth"
  $PY "$R/research/fullrange_sp/rescale_cosine.py" "$R/evaluation/v123_mid/v127_best.pth" "$DIR/resume_from_v127_ep150_base5e-4.pth" 5e-4 || exit 1
  CK=$DIR/resume_from_v127_ep150_base5e-4.pth
fi
echo "[$(date '+%F %T')] training $NAME on synthetic_fsp11 --resume $CK"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --lr 5e-4 --resume "$CK" --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
