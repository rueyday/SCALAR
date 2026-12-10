#!/bin/bash
# WIDTH 256 arm (Ruey 2026-11-20: "maybe a 256 run"): ~/spn-graffg256 = ~/spn-graffg with WIDTH 256 (attention + descriptors), tag ordinal_f8gb_w256.
# Semantic3D proof of concept for BIN-CENTRED GRAFF + PER-BIN GLOBAL SUMMARY (ordinal_f8gb, ~/spn-graffg; Ruey: "embed some global information about each bin")
# (copy of graff_sem3d.sh) Previous: the BIN-CENTRED GRAFF encoder (2026-11-20, Ruey: "train it on semantic 3D for a proof of
# concept").  Same recipe as spn_sem3d_f8 (lean K 8, main code: best val 33.99 @ep14): train.py defaults, 400-epoch cosine,
# full epochs, stopped at epoch 64.  Arms: f8g seed 0 / 1 (~/spn-graff, encoder ordinal_f8g) and f8 seed 1 (main code: the
# baseline's seed noise).  Logs evaluation/pluckernet/<name>.log.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
DATA=/mnt/crucial/datasets/pluckernet/spn
STOP=64
for ARM in "f8gbw256 0 $HOME/spn-graffg256" "f8gbw256 1 $HOME/spn-graffg256"; do
  set -- $ARM; NAME=spn_sem3d_$1_s$2; [ "$1$2" = "f80" ] && NAME=spn_sem3d_f8
  LOG=$R/evaluation/pluckernet/$NAME.log; cd "$3"
  echo "[$(date +%T)] $NAME code $3" >> "$LOG"
  env WANDB=1 WANDB_PROJECT=scalepluckernet NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True taskset -c 0-7,16,17 \
    ~/miniconda3/envs/torch5090/bin/python train.py --dataset semantic3D --data_dir $DATA --name $NAME \
    --epochs 400 --train_epoch_size 0 --seed $2 --gpu_mem_frac 0.25 >> "$LOG" 2>&1 &
  pid=$!
  until grep -qE "Epoch ${STOP}, LR" "$LOG" || ! kill -0 $pid 2>/dev/null; do sleep 10; done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  echo "[$(date +%T)] $NAME stopped at epoch $STOP: $(grep 'best avg_inlier' "$LOG" | tail -1)" >> "$LOG"
done
echo DONE >> $R/evaluation/pluckernet/graffg256_sem3d.done
}
main "$@"
