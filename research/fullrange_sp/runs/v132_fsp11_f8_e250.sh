#!/usr/bin/env bash
# v132 (2026-11-17, Ruey: "launch a training of 250 epoch for v124 model" -> from scratch on fsp11): the shipped v124 architecture (lean K 8
# encoder, tag ordinal_f8, main checkout) FROM SCRATCH on synthetic_fsp11, train.py defaults (cosine 5e-4 -> 1e-6, 32000 pairs/epoch, cap 4000)
# but 250 epochs.  Earlier from-scratch fsp11 runs (v127 lr 1e-3, v129 5e-4 / 200 ep, v131 ext to 400) plateaued ~575 strict vs v124 ~615.
# Resumes from its own checkpoint.pth if restarted.  NEVER edit this file while unit v132 runs it.
#   systemd-run --user --unit v132 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v132_fsp11_f8_e250.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$R/third_party/ScalePluckerNet
NAME=v132_fsp11_f8_e250
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$SPN/output/synthetic_fsp11/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on synthetic_fsp11 $RESUME"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --epochs 250 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
