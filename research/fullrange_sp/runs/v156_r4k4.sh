#!/usr/bin/env bash
# v156_fsp13_r4k4 (2026-12-09; Ruey: "try bin 4", after 8 shells (v153) lost to 5 (v150) on the settled cells):
# the main encoder (rotary K 4 + |q|/max) with 4 shell edges (8,32,128,512 of 512: x4 spacing) instead of 5 (4,16,64,256,512);
# 97 inputs (2,322,689 params), tag ordinal_r4k4, code ~/spn-r4k4 (copy of the main submodule, only NUMS + ENCODER changed). v150's recipe exactly:
# from scratch on fsp13, train.py defaults (cosine 5e-4 -> 1e-6, 200 epochs), cap 4000, snapshots every 10 epochs.
# Compare per epoch with v150 (5 shells) on the ScanNet++ tune half: unit v156-eval (research/fullrange_sp/v156_eval.sh).
# NEVER edit this file while unit v156-chain runs it.
main() {
set -uo pipefail
SPN=$HOME/spn-r4k4; PY=~/miniconda3/envs/torch5090/bin/python; L=/home/rueyday/scale-aware-cross-modal-registration/evaluation/v156
NAME=v156_fsp13_r4k4; DS=synthetic_fsp13; DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR $L
exec >> $L/chain.log 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
snap() { local last=""
  while true; do
    if [ -f $DIR/checkpoint.pth ]; then m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        [ -n "$e" ] && [ $((e % 10)) = 0 ] && [ ! -f $DIR/checkpoint_ep$e.pth ] && cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
      fi; fi; sleep 30; done; }
if grep -q "train $NAME exit 0" $L/chain.log 2>/dev/null; then log "$NAME already trained"; exit 0; fi
snap & SP=$!
START=""; [ -f $DIR/checkpoint.pth ] && START="--resume $DIR/checkpoint.pth"
log "train $NAME (encoder $(cd $SPN && $PY -c 'import lib.model as m;print(m.ENCODER)')) $START"
systemd-run --user --wait --collect --unit $NAME -p MemoryMax=18G -p WorkingDirectory=$SPN \
  bash -c "env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 taskset -c 0-7,16,17 \
  $PY train.py --dataset $DS --name $NAME --epochs 200 --max_lines 4000 $START --gpu_mem_frac 0.45 >> $L/$NAME.log 2>&1"
rc=$?; sleep 60; kill $SP 2>/dev/null; log "train $NAME exit $rc"
}
main "$@"; exit
