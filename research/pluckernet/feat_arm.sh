#!/usr/bin/env bash
# Shell-summary A/B on Semantic3D (2026-10-30): the shipped encoder (8 ordinal quantile shells) with the per-shell
# mean/std of the three squared cosines replaced by SPN_FEAT -- "fourier:K" = shell means of cos 2k theta, k=1..K
# (K=1 is the shipped mean; std ~ k=2), "haar:L" = Haar wavelet coefficients of theta/90deg, levels 0..L-1 (= a
# 2^L-bin histogram up to a linear map).  Code = worktree ~/spn-feat (shipped narrow code + SPN_NUMS/SPN_FEAT, saved
# in the checkpoint config as ordinal_feat).  Same recipe and stop as the bins arms (400-epoch cosine, epoch 64), so
# the 8-bin baseline is spn_sem3d_shipped.  One arm per unit:
#   FEAT=fourier:4 systemd-run --user --unit spn_feat_f4 -p MemoryMax=20G -p OOMPolicy=continue bash research/pluckernet/feat_arm.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
DATA=/mnt/crucial/datasets/pluckernet/spn
STOP=${STOP_EPOCH:-64}
NAME=spn_sem3d_feat_${FEAT//:/}
LOG=$R/evaluation/pluckernet/$NAME.log
cd ~/spn-feat
echo "[$(date +%T)] $NAME feat $FEAT" >> "$LOG"
env SPN_FEAT=$FEAT WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 \
  PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir $DATA --name $NAME \
  --epochs 400 --train_epoch_size 0 --gpu_mem_frac ${GPU_FRAC:-0.15} >> "$LOG" 2>&1 &
pid=$!
until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
