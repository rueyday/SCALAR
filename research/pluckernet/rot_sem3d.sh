#!/bin/bash
# ROTATION-CUE test on Semantic3D (2026-11-20, Ruey: "to narrow down this is the issue, can you train a version with the
# rotation idea"): ~/spn-rot = ordinal_f8gb + absolute d d^T per line and per-bin mean d d^T (NOT rotation-invariant; tag
# ordinal_f8gb_rot), query rotated U[0,90] deg about a random axis per visit (validation seeded per pair) = PlueckerNet
# case 2's augmentation.  Same recipe as graff_sem3d.sh (train.py defaults, stop at epoch 64).  usage: SEED=n rot_sem3d.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
NAME=spn_sem3d_f8gbrot_s$SEED; LOG=$R/evaluation/pluckernet/$NAME.log; STOP=64
cd $HOME/spn-rot; echo "[$(date +%T)] $NAME code $(pwd) SPN_ROT_AUG=90" >> "$LOG"
env SPN_ROT_AUG=90 WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-7,16,17 \
  ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn --name $NAME \
  --epochs 400 --train_epoch_size 0 --seed $SEED --gpu_mem_frac 0.25 >> "$LOG" 2>&1 &
pid=$!
until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
}
main "$@"
