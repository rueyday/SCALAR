#!/usr/bin/env bash
# v117 (2026-11-07): FINE-TUNE of v114_fsp8_ext250 (best, ep281) on synthetic_fsp11 -- synthetic_gen.py fsp11 = fsp8's
# factors and labels on 40% fsp8 primitive scenes + 60% gravity-aligned built environments (city / rooms), calibrated on
# infinite-line structure stats against the real cells and Semantic3D (research/fullrange_sp/struct_stats.py).
# Ruey 2026-11-07: "launch the training automatically when it's ready".  Same recipe as v116 (Ruey 2026-11-05: "if the
# distribution is similar you can just fine tune it"): --init_from = weights only, fresh optimizer, cosine 1e-4 -> 1e-6
# over 60 epochs x 32000 pairs, cap 4000, shipped architecture (lib/model.py, bf16).
# Waits for the generator unit gen-fsp11 to exit, then trains only if it succeeded (its dataset/ symlinks exist).
#   systemd-run --user --unit v117 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v117_fsp11_ft.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp11
NAME=v117_fsp11_ft
INIT=$SPN/output/synthetic_fsp8/v114_fsp8_ext250/best_val_checkpoint.pth
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] waiting for gen-fsp11"
while systemctl --user is-active --quiet gen-fsp11; do sleep 300; done
for s in train valid; do
  if [ ! -e "$SPN/dataset/${DS}_$s" ]; then
    echo "[$(date '+%F %T')] $SPN/dataset/${DS}_$s missing: generation failed (see evaluation/gen_fsp11.log); not training"; exit 1
  fi
done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $START (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --epochs 60 --lr 1e-4 --max_lines 4000 $START --gpu_mem_frac ${GPU_FRAC:-0.8}
