#!/usr/bin/env bash
# Shell-summary A/B on Semantic3D (2026-10-30): the shipped encoder (8 ordinal quantile shells) with the per-shell
# mean/std of the three squared cosines replaced by SPN_FEAT, one arm after another --
#   "fourier:K" = shell means of cos 2k theta, k=1..K (K=1 is the shipped mean; the std ~ k=2)
#   "haar:L"    = Haar wavelet coefficients of theta/90deg, levels 0..L-1 (= a 2^L-bin histogram up to a linear map)
#   "<feat>@foot"  = same, neighbours ranked by foot-point distance |q_j - q_i| instead of Graff(1,3) (SPN_ORDER)
# ENC_W=256 widens the encoder MLP's hidden layers (in -> W -> W -> 128; shipped W = 128); name gets _w256.
# EXTRA=trip | trip,dist adds per-shell inputs (signed triple product; shell sparsity + junction ratio); name gets _x<extra>.
# NUMS=1,4,16,64,128,256 sets the shell edges; name gets _b<all edges> (e.g. _b8-32-128-512).  Older runs of 2026-10-30
# used _n<count> and _n<count>e<last edge>, which let two edge sets share a checkpoint dir.
# AMP=1 trains under bf16 autocast (networks only; geometry, cost and Sinkhorn fp32); name gets _amp.
# SEED=n repeats an arm with another training seed (--seed); name gets _s<n>.
# Code = worktree ~/spn-feat (shipped narrow code + SPN_NUMS/SPN_FEAT, saved in the checkpoint config as ordinal_feat).
# Same recipe and stop as the bins arms (400-epoch cosine, epoch 64), so the 8-bin baseline is spn_sem3d_shipped.
#   systemd-run --user --unit spn_feat -p MemoryMax=20G -p OOMPolicy=continue bash research/pluckernet/feat_chain.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
DATA=/mnt/crucial/datasets/pluckernet/spn
STOP=${STOP_EPOCH:-64}
cd ~/spn-feat
for ARM in ${ARMS:-fourier:4 haar:3 fourier:8}; do
  FEAT=${ARM%@*}; ORDER=graff; [ "$ARM" != "$FEAT" ] && ORDER=${ARM#*@}
  NAME=spn_sem3d_feat_${FEAT//:/}; [ "$ORDER" != graff ] && NAME=${NAME}_$ORDER; [ -n "${ENC_W:-}" ] && NAME=${NAME}_w$ENC_W; [ -n "${SEED:-}" ] && NAME=${NAME}_s$SEED; [ -n "${EXTRA:-}" ] && NAME=${NAME}_x${EXTRA//,/}; [ -n "${NUMS:-}" ] && NAME=${NAME}_b${NUMS//,/-}; [ "${AMP:-0}" = 1 ] && NAME=${NAME}_amp
  LOG=$R/evaluation/pluckernet/$NAME.log
  CK=~/spn-feat/output/semantic3D/$NAME/checkpoint.pth; RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"   # restarts resume
  echo "[$(date +%T)] $NAME feat $FEAT order $ORDER $RESUME" >> "$LOG"
  env SPN_FEAT=$FEAT SPN_ORDER=$ORDER SPN_ENC_W=${ENC_W:-0} SPN_EXTRA=${EXTRA:-} SPN_NUMS=${NUMS:-1,4,16,64,128,256,384,512} SPN_AMP=${AMP:-0} WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 \
    PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir $DATA --name $NAME \
    --epochs 400 --train_epoch_size 0 --seed ${SEED:-0} $RESUME --gpu_mem_frac ${GPU_FRAC:-0.15} >> "$LOG" 2>&1 &
  pid=$!
  until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
done
