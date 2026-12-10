#!/usr/bin/env bash
# fsp16 + v141 / v142 (2026-11-28, Ruey: "Do it make the data and do the fine tuning (the goal is to have one that work)",
# "performing well although cheated with distribution"):
#   gen   : synthetic_fsp16 (per-group factor banks + classifier-fitted noise/structure knobs + rule-only labels,
#           evaluation/fsp16_calib/{bank_*.npz,knobs.json}); 3k valid + 300k train, 16 workers, /mnt/crucial; then the
#           50/50 mix with fsp11 (v124's data) -> synthetic_mix16_11 on the nvme ($HOME/scalar_datasets_local; /mnt/crucial full);
#           then starts units v141 and v142.
#   v141  : FINE-TUNE of v124 on fsp16 only;   v142: FINE-TUNE of v124 on mix16_11.
#           cosine 1e-4 -> 1e-6, 40 epochs, --max_lines 3200, GPU frac 0.35 each, watcher snapshots every 10 epochs.
# NEVER edit this file while a unit runs it.
#   systemd-run --user --unit gen-fsp16 -p MemoryMax=24G -p Nice=10 bash .../fsp16_ft.sh gen
main() {
set -uo pipefail
MODE=$1
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$R/third_party/ScalePluckerNet
PY=~/miniconda3/envs/torch5090/bin/python
OUT=/mnt/crucial/scalar_datasets
LOC=$HOME/scalar_datasets_local
INIT=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
cd "$SPN"
if [ "$MODE" = gen ]; then
  exec >> "$R/evaluation/fullrange_sp/gen_fsp16.log" 2>&1
  if [ ! -d "$OUT/synthetic_fsp16_train/packed_v1" ]; then
    echo "[$(date '+%F %T')] generating synthetic_fsp16"
    env OMP_NUM_THREADS=1 $PY synthetic_gen.py fsp16 --name synthetic_fsp16 --out_dir $OUT --workers 16 --n_valid 3000 --n_train 300000
    rc=$?; echo "[$(date '+%F %T')] generation exit $rc"; [ $rc -eq 0 ] || exit $rc
  fi
  for s in train valid; do [ -e "$SPN/dataset/synthetic_fsp16_$s" ] || ln -s "$OUT/synthetic_fsp16_$s" "$SPN/dataset/synthetic_fsp16_$s"; done
  mkdir -p $LOC
  [ -d "$LOC/synthetic_mix16_11_train/packed_v1" ] || env MIX_OUT=$LOC $PY $R/research/fullrange_sp/mix_splits.py --name synthetic_mix16_11 \
      --src synthetic_fsp16:150000 synthetic_fsp11:150000 --split train --seed 161 || exit 1
  [ -d "$LOC/synthetic_mix16_11_valid/packed_v1" ] || env MIX_OUT=$LOC $PY $R/research/fullrange_sp/mix_splits.py --name synthetic_mix16_11 \
      --src synthetic_fsp16:1500 synthetic_fsp11:1500 --split valid --seed 161 || exit 1
  echo "[$(date '+%F %T')] data ready; starting v141 / v142"
  for u in v141 v142; do
    systemd-run --user --unit $u -p MemoryMax=20G -p Nice=5 -p OOMPolicy=continue bash $R/research/fullrange_sp/runs/fsp16_ft.sh $u
  done
  exit 0
fi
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
    taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 40 --lr 1e-4 --max_lines 3200 $START --gpu_mem_frac 0.35
  rc=$?; echo "[$(date '+%F %T')] exit $rc"; [ $rc -eq 0 ] && break; sleep 120
done
kill $WATCH 2>/dev/null
}
main "$@"; exit
