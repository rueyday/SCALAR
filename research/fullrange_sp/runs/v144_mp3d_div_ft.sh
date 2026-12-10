#!/usr/bin/env bash
# v144 (2026-11-29, Ruey: "a more diverse set that include our distribution range can help", "focus on indoor now"):
#   waits for unit mp3d-div-build -> pack synthetic_mp3d2 = v1 MP3D pairs + the DIVERSE pairs (8 subsample variants each, split by house,
#   same 4 valid houses as v143) -> FINE-TUNE v124 on it ONLY, cosine 1e-4 -> 1e-6, 30 epochs (v143 overfit its 1.8k pairs after ep1),
#   cap 3200, snapshots every 2 epochs (evaluated on ScanNet++ by mp3d2_watchdog.sh).  NEVER edit this file while unit v144 runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
DS=synthetic_mp3d2; NAME=v144_mp3d2_ft_f8; INIT=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
while systemctl --user is-active -q mp3d-div-build; do sleep 120; done
grep -q "build done" $R/evaluation/mp3d/build_div.log || { echo "mp3d-div-build ended without 'build done'"; exit 1; }
cd $R/data_prep/mp3d
[ -d "$SPN/dataset/${DS}_train/packed_v1" ] || $PY pack_mp3d.py --name $DS --k 8 --pairs pairs,pairs_div || exit 1
cd "$SPN"
while [ $(systemctl --user list-units --type=service --state=active --no-legend 'v1[0-9][0-9].service' | grep -vc v144) -ge 2 ]; do sleep 300; done
echo "[$(date '+%F %T')] slot free; training"
DIR=$SPN/output/$DS/$NAME; mkdir -p $DIR
( last=""; while true; do
    if [ -f $DIR/checkpoint.pth ]; then
      m=$(stat -c %Y $DIR/checkpoint.pth)
      if [ "$m" != "$last" ]; then
        sleep 20; last=$(stat -c %Y $DIR/checkpoint.pth)
        e=$($PY -c "import torch;print(torch.load('$DIR/checkpoint.pth',weights_only=False,map_location='cpu')['epoch'])" 2>/dev/null)
        if [ -n "$e" ] && [ $((e % 2)) -eq 0 ] && [ ! -f $DIR/checkpoint_ep$e.pth ]; then
          cp $DIR/checkpoint.pth $DIR/checkpoint_ep$e.pth && echo "[$(date '+%F %T')] watcher: saved checkpoint_ep$e.pth"
        fi
      fi
    fi
    sleep 30; done ) &
WATCH=$!
CK=$DIR/checkpoint.pth
for try in 0 1 2 3; do
  START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
  echo "[$(date '+%F %T')] training $NAME on $DS $START (attempt $try)"
  env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
    taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 30 --lr 1e-4 --max_lines 3200 $START --gpu_mem_frac 0.35
  rc=$?; echo "[$(date '+%F %T')] exit $rc"; [ $rc -eq 0 ] && break; sleep 120
done
kill $WATCH 2>/dev/null
}
main "$@"; exit
