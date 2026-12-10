#!/usr/bin/env bash
# v115 (2026-11-03): the shipped v2 encoder (lib/model.py, tag ordinal_f4t, bf16 autocast) trained FROM SCRATCH on
# synthetic_fsp9 -- fsp9_gen.py (now synthetic_gen.py fsp9) = fsp8 + the eight directions of the v114 failure analysis (few labels, small queries,
# slivers, symmetric scenes, structured query outliers, fragments, flat / single-face views, off-centre regions),
# calibrated against ScanNet++ / space / Spires with research/fullrange_sp/calib_synth.py (evaluation/fsp9_calib/).
# Ruey 2026-11-03: "launch the training with the same LR automatically when you're ready (run to 300 this time)":
# cosine 5e-4 -> 1e-6 over 300 epochs x 32000 pairs, cap 4000.  Same layout as v113_fsp8.sh; resumes either step.
#   systemd-run --user --unit v115 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v115_fsp9.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp9
NAME=v115_fsp9
STORE=/mnt/crucial/scalar_datasets
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$LOG" 2>&1
echo "[$(date +%T)] generating $DS -> $STORE"
OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 $PY synthetic_gen.py fsp9 --name $DS --out_dir $STORE --n_train ${N_TRAIN:-300000} \
  --n_valid ${N_VALID:-3000} --workers ${WORKERS:-20}
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || ln -s "$STORE/${DS}_$s" "$SPN/dataset/${DS}_$s"; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $RESUME (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --epochs 300 --max_lines 4000 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.82}
