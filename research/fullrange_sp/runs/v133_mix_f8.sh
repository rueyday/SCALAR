#!/usr/bin/env bash
# v133 (PREPARED 2026-11-19, not launched): lean K 8 (main checkout) FROM SCRATCH on synthetic_mix8_11_13 = 100k fsp8 + 100k fsp11 +
# 100k fsp13 pairs from the existing splits (research/fullrange_sp/mix_splits.py), train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs, cap 4000).
# Tests whether one run on the union of generators matches the two-stage checkpoints v117 (fsp8 -> fsp11) / v124 (fsp13 -> fsp11) (~615 strict)
# that every single-generator run (fsp11 571-581, fsp13 600, fsp8 598) falls short of.  Evidence: evaluation/data_study/.
# Resumes from its own checkpoint.pth if restarted.  NEVER edit this file while unit v133 runs it.
#   systemd-run --user --unit v133 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v133_mix_f8.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$R/third_party/ScalePluckerNet
NAME=v133_mix_f8
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$SPN/output/synthetic_mix8_11_13/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on synthetic_mix8_11_13 $RESUME"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_mix8_11_13 --name $NAME --max_lines 4000 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
