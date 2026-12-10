#!/usr/bin/env bash
# Shell-count A/B on Semantic3D (2026-10-30): the shipped encoder with K = 10, 12, 16 ordinal quantile shells instead of
# 8, one after another.  Edges generalise the shipped 8 exactly: K/2 geometric from rank 1 to 512/K, then K/2 linear at
# 512 j/(K/2).  Code = worktree ~/spn-bins (shipped code + SPN_NUMS, edges saved in the checkpoint config as
# ordinal_nums).  Same recipe as the 8-bin baseline spn_sem3d_shipped (train.py defaults, 400-epoch cosine) and stopped
# at the same point (epoch 64), so every arm sees the identical LR curve.
#   systemd-run --user --unit spn_bins -p MemoryMax=20G -p OOMPolicy=continue bash research/pluckernet/bins_chain.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
DATA=/mnt/crucial/datasets/pluckernet/spn
STOP=${STOP_EPOCH:-64}
cd ~/spn-bins
ALL="2:1,512 3:1,256,512 4:1,128,256,512 10:1,3,7,19,51,102,205,307,410,512 12:1,2,4,10,20,43,85,171,256,341,427,512 16:1,2,3,4,7,12,20,32,64,128,192,256,320,384,448,512"
for arm in ${ARMS:-$ALL}; do                                         # ARMS="16:..." runs a subset
  K=${arm%%:*}; NAME=spn_sem3d_bins$K
  [ -n "${ONLY:-}" ] && [ "$K" != "$ONLY" ] && continue; LOG=$R/evaluation/pluckernet/$NAME.log
  echo "[$(date +%T)] $NAME edges ${arm#*:}" >> "$LOG"
  env SPN_NUMS=${arm#*:} WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 \
    PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir $DATA --name $NAME \
    --epochs 400 --train_epoch_size 0 --gpu_mem_frac ${GPU_FRAC:-0.15} >> "$LOG" 2>&1 &
  pid=$!
  until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
done
