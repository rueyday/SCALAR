#!/usr/bin/env bash
# v109: the shell-count hypothesis on OUR data -- v108 (narrow encoder, synthetic_fsp7m, cap 5000, same recipe) with 4
# ordinal shells (edges 1,128,256,512 of 512) instead of 8.  On Semantic3D (69-line clouds) 4 bins led training val
# (34.0 vs 32.8) because 8 bins leaves 2-5 lines in the first shells; fsp7m clouds are ~10x larger, so this tests
# whether fewer bins still helps.  Code = worktree ~/spn-bins (shells from SPN_NUMS, saved as ordinal_nums).
#   systemd-run --user --unit v109 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v109_bins4.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp7m
NAME=v109_bins4
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd ~/spn-bins
exec >> "$LOG" 2>&1
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $RESUME (code $(pwd))"
exec env SPN_NUMS=1,128,256,512 WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --data_dir $SPN/dataset --out_dir $SPN/output $RESUME --gpu_mem_frac ${GPU_FRAC:-0.4}
