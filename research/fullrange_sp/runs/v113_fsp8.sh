#!/usr/bin/env bash
# v113 (2026-10-30): the shipped v2 encoder (lib/model.py, tag ordinal_f4t, bf16 autocast) trained on synthetic_fsp8 --
# fsp8_gen.py (now synthetic_gen.py fsp8): scenes = random compositions of geometric primitives (no scene types), every nuisance factor from one
# shared range wider than the real cells, the shared region's centre anywhere, uniform cap 4000 (Ruey's requirement).
# Step 1 writes the split (resumable shard by shard) to /mnt/crucial/scalar_datasets with symlinks in dataset/;
# step 2 trains with the standard recipe (200 x 32000 pairs, cosine 5e-4) at --max_lines 4000.  Resumes either step.
#   systemd-run --user --unit v113 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v113_fsp8.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp8
NAME=v113_fsp8
STORE=/mnt/crucial/scalar_datasets
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$LOG" 2>&1
echo "[$(date +%T)] generating $DS -> $STORE"
OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 $PY synthetic_gen.py fsp8 --name $DS --out_dir $STORE --n_train ${N_TRAIN:-300000} \
  --n_valid ${N_VALID:-3000} --workers ${WORKERS:-20}
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || ln -s "$STORE/${DS}_$s" "$SPN/dataset/${DS}_$s"; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $RESUME (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --max_lines 4000 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.82}
