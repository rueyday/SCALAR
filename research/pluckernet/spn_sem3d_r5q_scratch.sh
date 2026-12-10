#!/bin/bash
# Slide 15 (Ruey 2026-12-04: "update our method from scratch with the new encoder"): the SHIPPED encoder (ordinal_r5q, main lib/model.py)
# from scratch on Semantic3D with spn_sem3d_fair_scratch's recipe exactly (spn_fair data, train.py defaults, batch 12), stopped after
# epoch 25 (from-scratch Semantic3D runs peak at ep 8-18), then the slide-15 sweeps -> evaluation/pluckernet/slide_inv/r5q/.
R=/home/rueyday/scale-aware-cross-modal-registration; PY=$HOME/miniconda3/envs/torch5090/bin/python; N=spn_sem3d_r5q_scratch
D=$R/evaluation/pluckernet/slide_inv/r5q; LOG=$R/evaluation/pluckernet/$N.log
cd $R/third_party/ScalePluckerNet
OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 NUMPY_MADVISE_HUGEPAGE=0 nice -n 10 $PY -u train.py --dataset semantic3D \
  --data_dir /mnt/crucial/datasets/pluckernet/spn_fair --name $N --epochs 200 --train_epoch_size 0 --iter_size 12 --max_bucket 12 --gpu_mem_frac 0.3 >> $LOG 2>&1 &
P=$!
until grep -q "epoch 26 \[0/" $LOG 2>/dev/null || ! kill -0 $P 2>/dev/null; do sleep 10; done
kill $P 2>/dev/null; wait $P 2>/dev/null
echo "[$(date +%T)] stopped after epoch 25" >> $LOG
cd $R; CK="--ckpt ours_r5q_scratch=spn:third_party/ScalePluckerNet/output/semantic3D/$N/best_val_checkpoint.pth"
for L in 0 -2 -1.5 -1 -0.5 0.5 1 2 3; do $PY -u research/pluckernet/eval_sem3d.py --flip 0.5 --seeds 1 --scale_level=$L $CK --out $D/scale_L$L.json >> $D/eval.log 2>&1; done
for A in 30 60 90 120 150 180; do $PY -u research/pluckernet/eval_sem3d.py --flip 0.5 --seeds 1 --rot_deg $A $CK --out $D/rot_$A.json >> $D/eval.log 2>&1; done
echo "[$(date +%T)] DONE" >> $D/eval.log
