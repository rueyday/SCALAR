#!/usr/bin/env bash
# v112: v111 (v108 recipe + fjoint:4 + foot ordering + encoder width 256) with 4 ordinal shells (1,128,256,512) instead of 8 -- does the Semantic3D 4-bin gain transfer to large maps now that each shell is described by richer features? (v109 = the same question on the shipped encoder: 4 bins lost.) Stopped at epoch 30 like v110/v111.
# instead of 48->256->256->128.  Code = worktree ~/spn-narrow (HEAD d478608 + the uncommitted train/registration/gen
# files + the narrow MLP, tag 'ordinal_q'); output next to v107 in the main checkout.
#   systemd-run --user --unit v108 -p MemoryMax=48G -p OOMPolicy=continue bash research/fullrange_sp/runs/v108_narrow.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$R/third_party/ScalePluckerNet
DS=synthetic_fsp7m
NAME=v112_fjoint_foot_bins4
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd ~/spn-feat
exec >> "$LOG" 2>&1
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date +%T)] training $NAME on $DS $RESUME (code $(pwd))"
env SPN_NUMS=1,128,256,512 SPN_FEAT=fjoint:4 SPN_ORDER=foot SPN_ENC_W=256 WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --data_dir $SPN/dataset --out_dir $SPN/output $RESUME --gpu_mem_frac ${GPU_FRAC:-0.82} &
PID=$!
STOP=${STOP_EPOCH:-30}
while kill -0 $PID 2>/dev/null; do
  if grep -q "best avg_inlier_ratio .* at epoch" "$LOG" && grep -qE "^.* epoch $STOP \[" "$LOG"; then echo "[$(date +%T)] reached epoch $STOP, stopping"; kill $PID; break; fi
  sleep 60
done
wait $PID || true
