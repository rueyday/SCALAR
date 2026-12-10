#!/usr/bin/env bash
# Case 3: OUR matcher (ScalePluckerNet, the final architecture and the v102 recipe) trained on their Semantic3D pairs
# as-is, no scale signal (our encoder is scale-invariant).  Build the data first: research/pluckernet/make_sem3d_spn.py.
# Same number of passes over the data as case 2 (400 epochs over the 1683 pairs); train.py's defaults otherwise
# (cosine 5e-4, 32 samples/step, plan BCE only, same-shape buckets, cap 5000).
#   research/pluckernet/launch_spn_sem3d.sh    -> ScalePluckerNet/output/semantic3D/spn_sem3d, log evaluation/pluckernet/spn_sem3d.log
# EXTRA= adds train.py flags, e.g. PlueckerNet's schedule: EXTRA='--schedule exp --lr 1e-3 --iter_size 12 --max_bucket 12'.
# Resumable.  Do not run while another training/eval holds the GPU.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)          # repo root
SPN=${SPN:-$R/third_party/ScalePluckerNet}       # the final ScalePluckerNet code (2026-10-29)
DATA=${DATA:-/mnt/crucial/datasets/pluckernet/spn}
NAME=${NAME:-spn_sem3d}
[ -f "$DATA/semantic3D_valid/s_gt.pkl" ] || { echo "run research/pluckernet/make_sem3d_spn.py first"; exit 1; }
CK=$SPN/output/semantic3D/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
mkdir -p "$R/evaluation/pluckernet"
systemd-run --user --collect --unit="$NAME" -p MemoryMax="${TRAIN_MEM:-20G}" -p OOMPolicy=continue \
  -E NUMPY_MADVISE_HUGEPAGE=0 -E OMP_NUM_THREADS=2 -E PYTHONUNBUFFERED=1 -E WANDB=1 -E WANDB_PROJECT=scalepluckernet \
  -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash -c "cd $SPN && $HOME/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir $DATA \
           --name $NAME $RESUME --epochs 400 --train_epoch_size 0 ${EXTRA:-} \
           --gpu_mem_frac ${GPU_FRAC:-0.50} >> $R/evaluation/pluckernet/$NAME.log 2>&1"
echo "started unit $NAME -> $R/evaluation/pluckernet/$NAME.log"
