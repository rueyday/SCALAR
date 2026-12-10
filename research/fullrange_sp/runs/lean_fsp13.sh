#!/usr/bin/env bash
# v122 / v123 (2026-11-09): LEAN ENCODER from scratch on fsp13.  Ruey 2026-11-09: drop the joint terms and the triple product
# ("good enough to show that we should drop them ... they look over engineering"; ep101 real-cell ablation v120/v121 vs v118,
# evaluation/eval_ablation_ep101.*), "automatically start two training both with no joint and no triple, but one will have more
# fourier embedding (like 8)".  Code = ~/spn-f4 (K 4: 12 x 8 = 96 inputs, tag ordinal_f4) and ~/spn-f8 (K 8: 24 x 8 = 192 inputs,
# tag ordinal_f8): copies of the main checkout's third_party/ScalePluckerNet with only lib/model.py changed; features = the shipped
# harmonic columns exactly (max |diff| 0), Sim(3)+sign invariant.  Main checkout and v117 untouched.
# Recipe = train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs x 32000 pairs), synthetic_fsp13, --max_lines 4000 (fsp13 grid tops at 4000).
#   usage: lean_fsp13.sh 4|8      (started by lean_fsp13_wait.sh once the fsp13 train split exists)
# Pinned to the P-cores (0-7, 16, 17): the training main thread is CPU-bound (kernel launches); on an E-core v123 ran 0.87 s/step,
# pinned 0.67 (2026-11-10).
set -uo pipefail
K=$1
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$HOME/spn-f$K
DS=synthetic_fsp13
NAME=$([ "$K" = 4 ] && echo v122_fsp13_f4 || echo v123_fsp13_f8)
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$LOG" 2>&1
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $RESUME (code $(pwd), K=$K)"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --max_lines 4000 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
