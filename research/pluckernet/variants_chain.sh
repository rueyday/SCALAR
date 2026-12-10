#!/bin/bash
# 0.5 overlap + RoPE self-attention / rotary encoder features / both (spn_variants.py), Semantic3D fair setting from scratch, recipe of
# spn_sem3d_fair_scratch (batch 12, full epochs, 200-epoch cosine) STOPPED after epoch 25; 2 seeds each, + a full-length re-run of
# overlap-0.5 seed 1 (the first one was cut at ep~17).  Two runs at a time.  Then top-200 at 1x per arm.
cd "$(dirname "$0")/../.."
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/variants; mkdir -p $D
run() {   # name overlap rotary rope seed
  local L=$R/$D/$1.log
  SPN_OVERLAP=$2 SPN_ROTARY=$3 SPN_ROPE=$4 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 $PY -u research/pluckernet/spn_variants.py train \
    --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair --name $1 --epochs 200 --train_epoch_size 0 \
    --iter_size 12 --max_bucket 12 --seed $5 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $1 stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
}
ARMS=("spn_sem3d_ov0.5rope_s0 0.5 0 1 0" "spn_sem3d_ov0.5rope_s1 0.5 0 1 1" "spn_sem3d_ov0.5rot_s0 0.5 1 0 0" "spn_sem3d_ov0.5rot_s1 0.5 1 0 1"
      "spn_sem3d_ov0.5rotrope_s0 0.5 1 1 0" "spn_sem3d_ov0.5rotrope_s1 0.5 1 1 1" "spn_sem3d_ov0.5_s1b 0.5 0 0 1")
for ((i=0; i<${#ARMS[@]}; i+=2)); do
  run ${ARMS[$i]} & [ -n "${ARMS[$((i+1))]:-}" ] && run ${ARMS[$((i+1))]} & wait
done
S=third_party/ScalePluckerNet/output/semantic3D
for a in "${ARMS[@]}"; do
  set -- $a
  SPN_OVERLAP=$2 SPN_ROTARY=$3 SPN_ROPE=$4 OMP_NUM_THREADS=2 $PY -u research/pluckernet/spn_variants.py eval --rot_scale 1.5 --flip 0.5 --seeds 1 \
    --ckpt ${1#spn_sem3d_}=spn:$S/$1/best_val_checkpoint.pth --out $D/top200_${1#spn_sem3d_}.json >> $D/eval.log 2>&1
done
echo "[$(date +%T)] DONE" >> $D/summary.txt
