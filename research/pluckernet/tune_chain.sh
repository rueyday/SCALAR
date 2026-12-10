#!/bin/bash
# Parameter sweep on the base (0.5 overlap + rotary features), Semantic3D fair setting from scratch, recipe of the variant runs (batch 12,
# full epochs, 200-epoch cosine, stop after epoch 25), 2 seeds, ONE run at a time (the other GPU slot = pn-r2-s01to1).  Starts when
# spn-softrot is done.  Each arm changes one thing: LR 2.5e-4 / 1e-3 (default 5e-4), K 4 / 12 (8), 12 or 6 shells (8), overlap 0.75 (0.5).
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q spn-softrot; do sleep 30; done
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/tune; mkdir -p $D
N12=1,2,4,8,16,32,64,128,192,256,384,512; N6=1,4,16,64,256,512
ARMS=("lr25e5 0.5 8 - 2.5e-4" "lr1e3 0.5 8 - 1e-3" "k4 0.5 4 - 5e-4" "k12 0.5 12 - 5e-4" "sh12 0.5 8 $N12 5e-4" "sh6 0.5 8 $N6 5e-4" "ov075 0.75 8 - 5e-4")
run() {   # tag overlap K NUMS lr seed
  local n=spn_sem3d_tune_$1_s$6; local L=$R/$D/$n.log; local nums=$4; [ "$nums" = "-" ] && nums=""
  SPN_OVERLAP=$2 SPN_ROTARY=1 SPN_K=$3 SPN_NUMS=$nums OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 \
    $PY -u research/pluckernet/spn_variants.py train --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair --name $n \
    --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --seed $6 --lr $5 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $n stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
  SPN_OVERLAP=$2 SPN_ROTARY=1 SPN_K=$3 SPN_NUMS=$nums OMP_NUM_THREADS=2 $PY -u research/pluckernet/spn_variants.py eval --rot_scale 1.5 --flip 0.5 --seeds 1 \
    --ckpt tune_$1_s$6=spn:third_party/ScalePluckerNet/output/semantic3D/$n/best_val_checkpoint.pth --out $D/top200_$1_s$6.json >> $D/eval.log 2>&1
}
for a in "${ARMS[@]}"; do for s in 0 1; do run $a $s; done; done
echo "[$(date +%T)] TUNE DONE" >> $D/summary.txt
