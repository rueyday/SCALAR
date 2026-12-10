#!/usr/bin/env bash
# v118 (2026-11-07): the shipped v2 encoder (lib/model.py, tag ordinal_f4t, bf16) trained FROM SCRATCH on synthetic_fsp12 --
# synthetic_gen.py fsp12 = fsp9's pair builder with fsp11's built-environment scene mix (70%), off-centre shared regions,
# flat scenes, structured query outliers / fragments / small queries at fsp10's strength, label floor 30, size grid capped
# at 3200 -- calibrated against the q3200 cells (calib_synth.py CALIB_Q3200=1, evaluation/fsp12_calib/).
# Ruey 2026-11-07: "regenerate the dataset according to the past findings and the new dataset with Semantic3D then launch
# another training", "train it from scratch".  Recipe = train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs x 32000 pairs),
# --max_lines 3200 (the new cap).  Generation at nice 19 (SLAM jobs keep priority); the unit starts at MemoryMax 8G and
# raises itself to 40G before training. fsp12 = FULL RANGE (Ruey 2026-11-07).  Resumes either step.
#   systemd-run --user --unit v118 -p MemoryMax=8G -p OOMPolicy=continue bash research/fullrange_sp/runs/v118_fsp12.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp12
NAME=v118_fsp12
STORE=/mnt/crucial/scalar_datasets
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"
exec >> "$LOG" 2>&1
echo "[$(date '+%F %T')] generating $DS -> $STORE"
OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 nice -n 19 $PY synthetic_gen.py fsp12 --name $DS --out_dir $STORE --n_train ${N_TRAIN:-300000} \
  --n_valid ${N_VALID:-3000} --workers ${WORKERS:-20}
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || ln -s "$STORE/${DS}_$s" "$SPN/dataset/${DS}_$s"; done
systemctl --user set-property --runtime v118 MemoryMax=40G || true
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $RESUME (code $(pwd))"
exec env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --max_lines 3200 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.75}
