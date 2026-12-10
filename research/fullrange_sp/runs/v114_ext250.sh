#!/usr/bin/env bash
# v114 (2026-11-02, Ruey: "relaunch the training and run it till like 250 epoch to see if it help"): v113_fsp8 continued
# from its epoch-181 checkpoint to epoch 250, same code / data / recipe.  The cosine schedule is STRETCHED to 251 epochs
# (scheduler T_0 201 -> 251, LR at epoch 182 = 8.8e-5 -> 1e-6 at 250) in a patched copy of the checkpoint, because
# resuming the 201-epoch warm-restart cosine past epoch 200 would restart the LR at 5e-4.  v113's own files are untouched.
# 2026-11-03 (Ruey: "run it to 300, but the LR might be starved"): extended to epoch 300 -- checkpoint.pth (ep224)
# re-stretched to T_0=301 (LR 1.4e-5 -> 7.5e-5 at ep225, 1e-6 at 300); the T_0=251 state is checkpoint_T251_backup.pth.
#   systemd-run --user --unit v114 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v114_ext250.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
NAME=v114_fsp8_ext250
DIR=$SPN/output/synthetic_fsp8/$NAME
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$DIR/checkpoint.pth; [ -f "$CK" ] || CK=$DIR/resume_from_v113_ep181_T251.pth
echo "[$(date +%T)] training $NAME --resume $CK"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset synthetic_fsp8 --name $NAME --max_lines 4000 --epochs 300 --resume "$CK" --gpu_mem_frac ${GPU_FRAC:-0.82}
