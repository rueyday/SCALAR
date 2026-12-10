#!/usr/bin/env bash
# v125 (2026-11-11, Ruey: "v123 seems promising, so cache 200 check point, but also run it till 300 (I'll probably stop you midway)"):
# v123_fsp13_f8 (lean K 8, fsp13) continued from its epoch-190 best_val checkpoint to epoch 300 (ep200 was lost, see below), same code (~/spn-f8) / data / recipe.
# 1. waits for unit v123 to end with "exit 0"; 2. caches v123's 200-epoch result in its own dir (checkpoint_ep200.pth,
# best_val_checkpoint_200run.pth -- v123's files are otherwise untouched); 3. stretch_cosine.py: cosine T_0 201 -> 301 in a patched copy
# (LR ~1.25e-4 at epoch 201 -> 1e-6 at 300; plain --resume would warm-restart at 5e-4); v123's best is copied in as the starting best.
# Resumes from its own checkpoint.pth if restarted.  P-cores (feedback_pin_training_pcores); runs alongside v124.
#   systemd-run --user --unit v125 -p MemoryMax=28G -p OOMPolicy=continue bash research/fullrange_sp/runs/v125_ext300.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$HOME/spn-f8
SRC=$SPN/output/synthetic_fsp13/v123_fsp13_f8
NAME=v125_fsp13_f8_ext300
DIR=$SPN/output/synthetic_fsp13/$NAME
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$DIR/checkpoint.pth
if [ ! -f "$CK" ]; then
  # 2026-11-12: v123's ep200 checkpoint and ep195 best were overwritten by an accidental restart (see $SRC/accidental_restart_2026-11-12/);
  # continue from the ep190 best_val snapshot (full trainer state; epochs 191-200 ran at LR ~1e-6, val +0.008).
  mkdir -p $DIR
  cp -n $SRC/checkpoint_ep190.pth $DIR/best_val_checkpoint.pth
  $PY $R/research/fullrange_sp/stretch_cosine.py $SRC/checkpoint_ep190.pth $DIR/resume_from_v123_ep190_T301.pth 300 || exit 1
  CK=$DIR/resume_from_v123_ep190_T301.pth
fi
echo "[$(date '+%F %T')] training $NAME --resume $CK"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp13 --name $NAME --max_lines 4000 --epochs 300 --resume "$CK" --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
