#!/usr/bin/env bash
# v119 (2026-11-08): FINE-TUNE of v114_fsp8_ext250 (best, ep281) on synthetic_fsp12 (the full-range, 3200-grid split v118 trains on
# from scratch).  Ruey 2026-11-08: "can you launch another training in parallel?" -> chose "Fine-tune v114 on fsp12".  v116/v117
# recipe: --init_from = weights only, fresh optimizer, cosine 1e-4 -> 1e-6 over 60 epochs x 32000 pairs, cap 3200 (as v118).
# Runs next to v118 (2 concurrent trainings max):
#   systemd-run --user --unit v119 -p MemoryMax=20G -p OOMPolicy=continue bash research/fullrange_sp/runs/v119_fsp12_ft.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp12
NAME=v119_fsp12_ft
INIT=$SPN/output/synthetic_fsp8/v114_fsp8_ext250/best_val_checkpoint.pth
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$LOG" 2>&1
CK=$SPN/output/$DS/$NAME/checkpoint.pth
START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $START (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --epochs 60 --lr 1e-4 --max_lines 3200 $START --gpu_mem_frac ${GPU_FRAC:-0.35}
