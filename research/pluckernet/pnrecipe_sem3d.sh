#!/bin/bash
# OUR model on PLUECKERNET'S OPTIMIZER RECIPE (2026-11-20, Ruey: "yes" to narrowing the Semantic3D gap): ~/spn-graffg (ordinal_f8gb,
# best invariant arm 34.8), Adam lr 1e-3, x0.99/epoch (--schedule exp), 12 pairs per step, NO gradient clipping (SPN_CLIP=inf),
# 400 epochs over the 1683 pairs (PN: best at ep236).  Log evaluation/pluckernet/spn_sem3d_f8gb_pnrecipe.log.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; NAME=spn_sem3d_f8gb_pnrecipe
cd $HOME/spn-graffg
exec >> $R/evaluation/pluckernet/$NAME.log 2>&1
echo "[$(date +%T)] $NAME code $(pwd)"
env SPN_CLIP=inf WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-7,16,17 \
  ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn --name $NAME \
  --epochs 400 --train_epoch_size 0 --lr 1e-3 --schedule exp --gamma 0.99 --iter_size 12 --max_bucket 12 --gpu_mem_frac 0.25
echo "[$(date +%T)] exit $?"
}
main "$@"
