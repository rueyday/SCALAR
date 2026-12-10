#!/bin/bash
# Shell-overlap study on Semantic3D fair setting (spn_fair: rot x1.5, scale 0.1-10, 50% flips), from scratch, the recipe of
# spn_sem3d_fair_scratch (f = 0, seed 0: val 33.89 @ep7, top-200 24.4): batch 12, full epochs, 200-epoch cosine, STOPPED after epoch 25
# (peak ~ep7).  Two runs at a time.  Then top-200 at 1x for each best checkpoint with the matching overlap.
cd "$(dirname "$0")/../.."
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25
run() {   # f seed
  local N=spn_sem3d_ov$1_s$2; local L=$R/evaluation/pluckernet/overlap/$N.log
  SPN_OVERLAP=$1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 $PY -u research/pluckernet/shell_overlap.py train \
    --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair --name $N --epochs 200 --train_epoch_size 0 \
    --iter_size 12 --max_bucket 12 --seed $2 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $N stopped: $(grep 'best avg' $L | tail -1)" >> $R/evaluation/pluckernet/overlap/summary.txt
}
mkdir -p evaluation/pluckernet/overlap
run 0 1 & run 0.1 0 & wait
run 0.1 1 & run 0.25 0 & wait
run 0.25 1 & run 0.5 0 & wait
run 0.5 1; wait
S=third_party/ScalePluckerNet/output/semantic3D
for a in "0 0 spn_sem3d_fair_scratch" "0 1 spn_sem3d_ov0_s1" "0.1 0 spn_sem3d_ov0.1_s0" "0.1 1 spn_sem3d_ov0.1_s1" "0.25 0 spn_sem3d_ov0.25_s0" \
         "0.25 1 spn_sem3d_ov0.25_s1" "0.5 0 spn_sem3d_ov0.5_s0" "0.5 1 spn_sem3d_ov0.5_s1"; do
  set -- $a
  SPN_OVERLAP=$1 OMP_NUM_THREADS=2 $PY -u research/pluckernet/shell_overlap.py eval --rot_scale 1.5 --flip 0.5 --seeds 1 \
    --ckpt ov$1_s$2=spn:$S/$3/best_val_checkpoint.pth --out evaluation/pluckernet/overlap/top200_ov$1_s$2.json >> evaluation/pluckernet/overlap/eval.log 2>&1
done
echo "[$(date +%T)] DONE" >> evaluation/pluckernet/overlap/summary.txt
