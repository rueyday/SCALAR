#!/bin/bash
# GNN depth, second batch (Ruey 2026-12-06: "maybe we can cut it to 6 layers?"): arm l3 = 3 self/cross pairs (6 layers), same protocol;
# if there's any trade off"): shipped encoder (5 shells, rotary K 4, |q|/max), arms base = 6 self/cross pairs (12 layers, same-session
# control) and l4 = 4 pairs (8 layers); x2 data (spn_fair2), stop after epoch 25, 3 seeds, ONE training at a time (v153 holds the other
# slot); top-200 at rotation x2, 50% sign flips, 1x = kpool_chain.sh's protocol.  Harness research/pluckernet/enc_ablate.py (ENC_PAIRS).
cd "$(dirname "$0")/../.."
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/depth; mkdir -p $D
run() {   # arm PAIRS seed
  local n=spn_sem3d_r2_r5k4_$1_s$3; local L=$R/$D/$n.log
  ENC_PAIRS=$2 WANDB=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 \
    $PY -u research/pluckernet/enc_ablate.py train --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair2 --name $n \
    --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --seed $3 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $n stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
  ENC_PAIRS=$2 OMP_NUM_THREADS=2 $PY -u research/pluckernet/enc_ablate.py eval --rot_scale 2 --flip 0.5 --seeds 1 \
    --scale_level=0 --ckpt $1_s$3=spn:third_party/ScalePluckerNet/output/semantic3D/$n/best_val_checkpoint.pth \
    --out $D/top200_$1_s$3.json >> $D/eval.log 2>&1
  echo "[$(date +%T)] $n top200: $($PY -c "import json,sys;m=json.load(open(sys.argv[1]))['models'];print({k:(round(v['summary']['prec200'],2),v['summary']['strict']) for k,v in m.items()})" $D/top200_$1_s$3.json)" >> $R/$D/summary.txt
}
until grep -q "DEPTH DONE" $D/summary.txt; do sleep 30; done   # after depth_chain.sh (one training slot)
for s in 0 1 2; do run l3 3 $s; done
echo "[$(date +%T)] DEPTH2 DONE" >> $D/summary.txt
