#!/usr/bin/env bash
# v124 (2026-11-11): FINE-TUNE of v123_fsp13_f8 (lean encoder K 8, best_val ep173 snapshot, taken while v123 still trains) on synthetic_fsp11 = v117's data and
# recipe.  Ruey 2026-11-11: "when the resource is free enough, launch a finetuning of v123 on v117 dataset" -- after v123 trailed v117
# on the real cells (ep173 strict 580 vs 616) and fsp13's near-twins did not reduce flips (evaluation/eval_v123_ep173_flips.txt).
# v117's recipe exactly: --init_from = weights only, fresh optimizer, cosine 1e-4 -> 1e-6 over 60 epochs x 32000 pairs, cap 4000.
# Code = ~/spn-f8 (tag ordinal_f8).  Runs IN PARALLEL with v123 (Ruey 2026-11-11 "can you finetune in parallel"; first queued
# behind it), so it starts from the ep173 snapshot (= v123's best_val at launch, evaluated in evaluation/eval_v123_ep173.*).
# Resumes from its own checkpoint if restarted.  Pinned to the P-cores (feedback_pin_training_pcores).
#   systemd-run --user --unit v124 -p MemoryMax=20G -p OOMPolicy=continue bash research/fullrange_sp/runs/v124_fsp11_ft_f8.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$HOME/spn-f8
DS=synthetic_fsp11
NAME=v124_fsp11_ft_f8
INIT=$R/evaluation/v123_mid/v123_ep173.pth
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$LOG" 2>&1
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || { echo "dataset/${DS}_$s missing; not training"; exit 1; }; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $START (code $(pwd))"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 60 --lr 1e-4 --max_lines 4000 $START --gpu_mem_frac ${GPU_FRAC:-0.4}
echo "[$(date '+%F %T')] exit $?"
