#!/usr/bin/env bash
# v108: v107's control -- same split (synthetic_fsp7m), same recipe, line cap 5000 (Ruey 2026-10-30), encoder MLP 48->128->128->128 (the pre-wide one)
# instead of 48->256->256->128.  Code = worktree ~/spn-narrow (HEAD d478608 + the uncommitted train/registration/gen
# files + the narrow MLP, tag 'ordinal_q'); output next to v107 in the main checkout.
#   systemd-run --user --unit v108 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v108_narrow.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp7m
NAME=v108_narrow_cap5k
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd ~/spn-narrow
exec >> "$LOG" 2>&1
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $RESUME (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --data_dir $SPN/dataset --out_dir $SPN/output $RESUME --gpu_mem_frac ${GPU_FRAC:-0.82}
