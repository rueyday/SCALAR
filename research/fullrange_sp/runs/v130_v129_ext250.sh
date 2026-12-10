#!/usr/bin/env bash
# v130 (2026-11-15, Ruey: "Evaluate it, and if it's good leave it running for another 50 epoch"): v129_fsp11_f8 (lean K 8 from scratch on fsp11,
# LR 5e-4) continued from its final epoch-200 checkpoint to epoch 250; stretch_cosine.py patches a COPY (T_0 201 -> 251, LR ~4.7e-5 at ep201 ->
# 1e-6 at 250; plain --resume would warm-restart at 5e-4); v129's files stay untouched, its best is copied in as the starting best.
# Resumes from its own checkpoint.pth if restarted. NEVER edit this file while unit v130 runs it.
#   systemd-run --user --unit v130 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v130_v129_ext250.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-f8
SRC=$SPN/output/synthetic_fsp11/v129_fsp11_f8
NAME=v130_fsp11_f8_ext250
DIR=$SPN/output/synthetic_fsp11/$NAME
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$DIR/checkpoint.pth
if [ ! -f "$CK" ]; then
  mkdir -p $DIR
  cp -n $SRC/best_val_checkpoint.pth $DIR/best_val_checkpoint.pth
  $PY $R/research/fullrange_sp/stretch_cosine.py $SRC/checkpoint.pth $DIR/resume_from_v129_ep200_T251.pth 250 || exit 1
  CK=$DIR/resume_from_v129_ep200_T251.pth
fi
echo "[$(date '+%F %T')] training $NAME --resume $CK"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --epochs 250 --resume "$CK" --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
