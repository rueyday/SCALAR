#!/usr/bin/env bash
# v143 (2026-11-28, Ruey: render idea for indoor; "train it without mixing (since we're finetuning it should see it already), let's
# see how it perform on just indoor direct (might want to train for a while though)"):
#   waits for unit mp3d-build to finish -> domain check (evaluation/mp3d/domain_check.txt) -> pack synthetic_mp3d (8 subsample variants
#   per pair, split by house) -> waits until fewer than 2 trainings run (Ruey's limit; v141/v142) -> FINE-TUNE v124 on synthetic_mp3d ONLY,
#   cosine 1e-4 -> 1e-6, 100 epochs, cap 3200, snapshots every 10 epochs.  Rank on the ScanNet++ cell vs v124.
# NEVER edit this file while unit v143 runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
DS=synthetic_mp3d; NAME=v143_mp3d_ft_f8; INIT=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
while systemctl --user is-active -q mp3d-build; do sleep 120; done
grep -q "build done" $R/evaluation/mp3d/build.log || { echo "mp3d-build ended without 'build done'"; exit 1; }
cd $R/data_prep/mp3d
[ -s $R/evaluation/mp3d/domain_check.txt ] || $PY domain_check.py --n 400 > $R/evaluation/mp3d/domain_check.txt 2>&1
[ -d "$SPN/dataset/${DS}_train/packed_v1" ] || $PY pack_mp3d.py --name $DS --k 8 || exit 1
cd "$SPN"
while [ $(systemctl --user list-units --type=service --state=active --no-legend 'v1[0-9][0-9].service' | grep -vc v143) -ge 2 ]; do sleep 300; done
echo "[$(date '+%F %T')] slot free; training"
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
