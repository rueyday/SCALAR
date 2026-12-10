#!/bin/bash
# One Semantic3D arm (2026-11-20, closing the gap to PlueckerNet): train.py defaults (400-epoch cosine, full epochs), stopped at STOP.
#   NAME=<run> CODE=<worktree> [STOP=100] [ROT=0] [FRAC=0.25] arm_sem3d.sh
#   spn_sem3d_f8gbabs  ~/spn-abs  : f8gb + absolute direction + ORIGIN-relative foot points (PlueckerNet's assumptions), no aug
#   spn_sem3d_f8gbedge ~/spn-edge : f8gb + learned per-bin edge network (PointNet-style, invariant inputs)
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; LOG=$R/evaluation/pluckernet/$NAME.log; STOP=${STOP:-100}
cd $CODE; echo "[$(date +%T)] $NAME code $(pwd) ROT=${ROT:-0}" >> "$LOG"
env SPN_ROT_AUG=${ROT:-0} WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-7,16,17 \
  ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir /mnt/crucial/datasets/pluckernet/spn --name $NAME \
  --epochs 400 --train_epoch_size 0 --seed ${SEED:-0} --gpu_mem_frac ${FRAC:-0.25} >> "$LOG" 2>&1 &
pid=$!
until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
}
main "$@"
