#!/usr/bin/env bash
# v116 (2026-11-05): FINE-TUNE of v114_fsp8_ext250 (best, ep281) on synthetic_fsp10 -- fsp10_gen.py (now synthetic_gen.py fsp10) = 40% plain fsp8
# pairs + fsp9's generator with symmetry / single-face off and every direction at reduced strength, calibrated against
# the CURRENT cells (ScanNet++ rendered reference, Spires v1m quarter-cropped, space; evaluation/fsp10_calib/).
# Ruey 2026-11-05: "inspect this new three dataset and the past lesson and generate another training data then launch
# another training" + "if the distribution is similar you can just fine tune it".  --init_from = weights only, fresh
# optimizer; cosine 1e-4 -> 1e-6 over 60 epochs x 32000 pairs, cap 4000, shipped architecture (lib/model.py, bf16).
#   systemd-run --user --unit v116 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v116_fsp10_ft.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp10
NAME=v116_fsp10_ft
INIT=$SPN/output/synthetic_fsp8/v114_fsp8_ext250/best_val_checkpoint.pth
STORE=/mnt/crucial/scalar_datasets
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$LOG" 2>&1
echo "[$(date +%T)] generating $DS -> $STORE"
OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 $PY synthetic_gen.py fsp10 --name $DS --out_dir $STORE --n_train ${N_TRAIN:-200000} \
  --n_valid ${N_VALID:-3000} --workers ${WORKERS:-20}
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || ln -s "$STORE/${DS}_$s" "$SPN/dataset/${DS}_$s"; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $START (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --epochs 60 --lr 1e-4 --max_lines 4000 $START --gpu_mem_frac ${GPU_FRAC:-0.8}
