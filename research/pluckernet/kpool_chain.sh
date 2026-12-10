#!/bin/bash
# Harmonics K and per-shell pooling on the SHIPPED encoder (ordinal_r5q), Ruey 2026-12-04 ("different number of frequency and maybe max
# instead of mean pooling"): arms base (K 8, mean = shipped, same-session control), K4, K12, max, meanmax; x2 data (spn_fair2),
# stop after epoch 25, 2 seeds, 2 trainings at a time; top-200 at rotation x2, 1x.  Harness research/pluckernet/enc_ablate.py.
cd "$(dirname "$0")/../.."
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/kpool; mkdir -p $D
run() {   # arm K POOL seed
  local n=spn_sem3d_r2_r5q_$1_s$4; local L=$R/$D/$n.log
  ENC_K=$2 ENC_POOL=$3 WANDB=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 \
    $PY -u research/pluckernet/enc_ablate.py train --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair2 --name $n \
    --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --seed $4 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $n stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
  ENC_K=$2 ENC_POOL=$3 OMP_NUM_THREADS=2 $PY -u research/pluckernet/enc_ablate.py eval --rot_scale 2 --flip 0.5 --seeds 1 \
    --scale_level=0 --ckpt $1_s$4=spn:third_party/ScalePluckerNet/output/semantic3D/$n/best_val_checkpoint.pth \
    --out $D/top200_$1_s$4.json >> $D/eval.log 2>&1
  echo "[$(date +%T)] $n top200: $($PY -c "import json,sys;m=json.load(open(sys.argv[1]))['models'];print({k:(round(v['summary']['prec200'],2),v['summary']['strict']) for k,v in m.items()})" $D/top200_$1_s$4.json)" >> $R/$D/summary.txt
}
for arm in "base 8 mean" "k4 4 mean" "k12 12 mean" "max 8 max" "meanmax 8 meanmax"; do
  set -- $arm; run $1 $2 $3 0 & run $1 $2 $3 1 & wait
done
echo "[$(date +%T)] KPOOL DONE" >> $D/summary.txt
