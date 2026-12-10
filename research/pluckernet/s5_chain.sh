#!/bin/bash
# 5 SHELLS (4,16,64,256,512), no overlap (Ruey 2026-12-04: "we used to rely on 8 bins because we can't infer rough spatial location, try 5 bins and rely on the new magnitude"): rotary alone vs rotary + |q|/max.
# Copied from qpe_chain.sh: |q|/max (Ruey's pick, 2026-12-04) with vs without a Fourier (positional) encoding of the scalar, on the base (0.5 overlap + rotary),
# x2 data (spn_fair2: rotation x2, scale 0.1-1), stop after epoch 25, top-200 at rotation x2.  Arms: base (no |q|, the missing x2
# control), max (+1 input), maxpe (|q|/max + cos/sin(k pi x), k=1..8, +17 inputs); 2 seeds each (qmax s0 already done), 2 at a time.
cd "$(dirname "$0")/../.."
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; STOP=25; D=evaluation/pluckernet/s5; mkdir -p $D
run() {   # qmag(none|max|maxpe) seed
  local n=spn_sem3d_r2_s5_q$1_s$2; local L=$R/$D/$n.log; local QM=$1; [ "$1" = none ] && QM=
  SPN_OVERLAP=0 SPN_NUMS=4,16,64,256,512 SPN_ROTARY=1 SPN_QMAG=$QM WANDB=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 \
    $PY -u research/pluckernet/spn_variants.py train --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn_fair2 --name $n \
    --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --seed $2 --gpu_mem_frac 0.25 >> $L 2>&1 &
  local pid=$!
  until grep -qE "Epoch ${STOP}, LR" $L || ! kill -0 $pid 2>/dev/null; do sleep 5; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $n stopped: $(grep 'best avg' $L | tail -1)" >> $R/$D/summary.txt
  SPN_OVERLAP=0 SPN_NUMS=4,16,64,256,512 SPN_ROTARY=1 SPN_QMAG=$QM OMP_NUM_THREADS=2 $PY -u research/pluckernet/spn_variants.py eval --rot_scale 2 --flip 0.5 --seeds 1 \
    --scale_level=0 --ckpt r2_s5_q$1_s$2=spn:third_party/ScalePluckerNet/output/semantic3D/$n/best_val_checkpoint.pth \
    --out $D/top200_s5_q$1_s$2_L0.json >> $D/eval.log 2>&1
  echo "[$(date +%T)] $n top200: $($PY -c "import json,sys;m=json.load(open(sys.argv[1]))['models'];print({k:round(v['summary']['prec200'],2) for k,v in m.items()})" $D/top200_s5_q$1_s$2_L0.json)" >> $R/$D/summary.txt
}
run none 0 & run none 1 & wait
run max 0 & run max 1 & wait
echo "[$(date +%T)] S5 DONE" >> $D/summary.txt
