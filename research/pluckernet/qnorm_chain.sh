#!/bin/bash
# |q| normalised by the map's farthest line (max) or its 95th percentile, + |q| raw again, on the base (0.5 overlap + rotary), on the x2 data
# (spn_fair2: rotation x2, scale 0.1-1, the new default), 2 seeds in parallel, stop after epoch 25; then top-200 at rotation x2 and 1x
# (raw also at 0.1x / 0.03x: it is not scale-invariant).  Starts when spn-extras is done.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q spn-extras; do sleep 30; done
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/qnorm; mkdir -p $D
run() {   # qmag seed
  local n=spn_sem3d_r2_q$1_s$2; local L=$R/$D/$n.log
  SPN_OVERLAP=0.5 SPN_ROTARY=1 SPN_QMAG=$1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 \
    $PY -u research/pluckernet/spn_variants.py train --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair2 --name $n \
    --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --seed $2 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $n stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
  for Lv in 0 -1 -1.5; do
    [ "$1" != raw ] && [ "$Lv" != 0 ] && continue
    SPN_OVERLAP=0.5 SPN_ROTARY=1 SPN_QMAG=$1 OMP_NUM_THREADS=2 $PY -u research/pluckernet/spn_variants.py eval --rot_scale 2 --flip 0.5 --seeds 1 \
      --scale_level=$Lv --ckpt r2_q$1_s$2=spn:third_party/ScalePluckerNet/output/semantic3D/$n/best_val_checkpoint.pth \
      --out $D/top200_q$1_s$2_L$Lv.json >> $D/eval.log 2>&1
  done
}
for q in max p95 raw; do run $q 0 & run $q 1 & wait; done
echo "[$(date +%T)] QNORM DONE" >> $D/summary.txt
