#!/usr/bin/env bash
# FROM-SCRATCH convergence test on synthetic_mp3d2 (2026-11-30, Ruey: "it could be our distributions are wildly different, so how fast is the
# convergence if we train it from scratch ... test that before finetuning (do this after the current tuning)").
# Waits for the round-1 arms (units hp_lr1e5, hp_lr3e5) to end, then trains the shipped architecture from random init on v144's exact data,
# train.py defaults (cosine 5e-4 -> 1e-6) over 60 epochs, cap 3200. Snapshots: every epoch to 10, then every 5 (hp_mp3d_eval.sh scores them
# on the ScanNet++ tune half vs v124).  NEVER edit while unit hp_scratch runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
NAME=hp_scratch; DS=synthetic_mp3d2; EP=60
exec >> "$R/evaluation/hp_mp3d/$NAME.log" 2>&1
while systemctl --user is-active -q hp_lr1e5 || systemctl --user is-active -q hp_lr3e5; do sleep 120; done
cd "$SPN"; DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ]; then
      m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then
        sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        if [ -n "$e" ] && { [ $e -le 10 ] || [ $((e % 5)) -eq 0 ] || [ $e -eq $EP ]; } && [ ! -f $DIR/checkpoint_ep$e.pth ]; then
          cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth.tmp && mv $DIR/checkpoint_ep$e.pth.tmp $DIR/checkpoint_ep$e.pth
        fi
      fi
    fi
    sleep 30; done ) &
echo "[$(date '+%F %T')] $NAME: from scratch, epochs $EP, lr 5e-4 (train.py default)"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs $EP --max_lines 3200 --gpu_mem_frac 0.35
echo "[$(date '+%F %T')] exit $?"; sleep 90; kill %1 2>/dev/null
}
main "$@"; exit
