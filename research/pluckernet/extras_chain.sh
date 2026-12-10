#!/bin/bash
# Extra features on the base (0.5 overlap + rotary), Semantic3D fair setting from scratch, same recipe (batch 12, stop after epoch 25), 2 seeds
# in parallel.  Starts when spn-tune AND pn-r2-s01to1 are done (two-training limit).  Arms: |q| raw, full q (diagnostic),
# closest-approach ratio, density profile.  Then top-200 at 1x.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q spn-tune || systemctl --user is-active -q pn-r2-s01to1; do sleep 30; done
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/extras; mkdir -p $D
ARMS=("qmagraw raw 0 0 0" "qvec - 1 0 0" "close - 0 1 0" "dens - 0 0 1")
run() {   # tag qmag qvec close dens seed
  local n=spn_sem3d_x_$1_s$6; local L=$R/$D/$n.log; local qm=$2; [ "$qm" = "-" ] && qm=""
  SPN_OVERLAP=0.5 SPN_ROTARY=1 SPN_QMAG=$qm SPN_QVEC=$3 SPN_CLOSE=$4 SPN_DENS=$5 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 \
    $PY -u research/pluckernet/spn_variants.py train --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair --name $n \
    --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --seed $6 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $n stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
  SPN_OVERLAP=0.5 SPN_ROTARY=1 SPN_QMAG=$qm SPN_QVEC=$3 SPN_CLOSE=$4 SPN_DENS=$5 OMP_NUM_THREADS=2 $PY -u research/pluckernet/spn_variants.py eval \
    --rot_scale 1.5 --flip 0.5 --seeds 1 --ckpt x_$1_s$6=spn:third_party/ScalePluckerNet/output/semantic3D/$n/best_val_checkpoint.pth \
    --out $D/top200_$1_s$6.json >> $D/eval.log 2>&1
}
for a in "${ARMS[@]}"; do run $a 0 & run $a 1 & wait; done
echo "[$(date +%T)] EXTRAS DONE" >> $D/summary.txt
