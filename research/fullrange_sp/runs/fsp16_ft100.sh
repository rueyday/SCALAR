#!/usr/bin/env bash
# v141 / v142 at 100 EPOCHS (Ruey 2026-11-28: "can you run 100 epoch instead"); otherwise identical to fsp16_ft.sh v141|v142
# (cosine 1e-4 -> 1e-6 over 100 epochs, cap 3200, snapshots every 10 epochs).  Started EARLY as units v141 / v142 so that
# fsp16_ft.sh gen's own `systemd-run --unit v141/v142` (40 epochs) fails on the name clash; each unit first waits for
# "data ready" in gen_fsp16.log.  NEVER edit this file while a unit runs it.
#   systemd-run --user --unit v141 -p MemoryMax=20G -p Nice=5 -p OOMPolicy=continue bash .../fsp16_ft100.sh v141
main() {
set -uo pipefail
MODE=$1
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$R/third_party/ScalePluckerNet
PY=~/miniconda3/envs/torch5090/bin/python
INIT=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
cd "$SPN"
until grep -q "data ready" "$R/evaluation/fullrange_sp/gen_fsp16.log"; do
  systemctl --user is-active -q gen-fsp16 || { sleep 5; grep -q "data ready" "$R/evaluation/fullrange_sp/gen_fsp16.log" || { echo "gen-fsp16 ended without data"; exit 1; }; }
  sleep 30
done
case $MODE in
  v141) DS=synthetic_fsp16;    NAME=v141_fsp16_ft_f8 ;;
  v142) DS=synthetic_mix16_11; NAME=v142_mix16_11_ft_f8 ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || { echo "dataset/${DS}_$s missing"; exit 1; }; done
DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ]; then
      m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then
        sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        if [ -n "$e" ] && [ $((e % 10)) -eq 0 ] && [ ! -f $DIR/checkpoint_ep$e.pth ]; then
          cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth && echo "[$(date '+%F %T')] watcher: saved checkpoint_ep$e.pth"
        fi
      fi
    fi
    sleep 60; done ) &
WATCH=$!
CK=$DIR/checkpoint.pth
for try in 0 1 2 3; do
  START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
  echo "[$(date '+%F %T')] training $NAME on $DS $START (attempt $try)"
  env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
    taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 100 --lr 1e-4 --max_lines 3200 $START --gpu_mem_frac 0.35
  rc=$?; echo "[$(date '+%F %T')] exit $rc"; [ $rc -eq 0 ] && break; sleep 120
done
kill $WATCH 2>/dev/null
}
main "$@"; exit
