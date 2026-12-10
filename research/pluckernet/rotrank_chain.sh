#!/bin/bash
# 0.5 overlap + rotary features + rank-as-is weighting (768 inputs), Semantic3D fair setting from scratch, same recipe (stop after epoch 25,
# 2 seeds).  Starts when spn-soft is done.  Then top-200 at 1x.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q spn-rank || systemctl --user is-active -q spn-soft; do sleep 30; done
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/variants
run() {   # name seed
  local L=$R/$D/$1.log
  SPN_OVERLAP=0.5 SPN_ROTARY=1 SPN_RANKFEAT=raw OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 $PY -u research/pluckernet/spn_variants.py train \
    --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair --name $1 --epochs 200 --train_epoch_size 0 \
    --iter_size 12 --max_bucket 12 --seed $2 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $1 stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
}
run spn_sem3d_ov0.5rotrk_s0 0 & run spn_sem3d_ov0.5rotrk_s1 1 & wait
S=third_party/ScalePluckerNet/output/semantic3D
for n in spn_sem3d_ov0.5rotrk_s0 spn_sem3d_ov0.5rotrk_s1; do
  SPN_OVERLAP=0.5 SPN_ROTARY=1 SPN_RANKFEAT=raw OMP_NUM_THREADS=2 $PY -u research/pluckernet/spn_variants.py eval --rot_scale 1.5 --flip 0.5 --seeds 1 \
    --ckpt ${n#spn_sem3d_}=spn:$S/$n/best_val_checkpoint.pth --out $D/top200_${n#spn_sem3d_}.json >> $D/eval.log 2>&1
done
echo "[$(date +%T)] ROTRANK DONE" >> $D/summary.txt
