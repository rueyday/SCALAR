#!/usr/bin/env bash
# v138 (2026-11-23, Ruey: "just to sanity check the model, generate a synthetic dataset that mimics the distribution of our three cells
# then launch a training of the current architecture on it"):
#   1. generate synthetic_fsp14 (synthetic_gen.py fsp14 = the cell-matched factor bank evaluation/fsp14_calib/bank_final.npz,
#      research/fullrange_sp/calib_bank.py; 3k valid seed 102 + 300k train seed 101, 22 workers) to /mnt/crucial/scalar_datasets
#      with symlinks in dataset/;
#   2. train the SHIPPED architecture (main checkout, lean K 8 'ordinal_f8') FROM SCRATCH on it: train.py defaults (cosine 5e-4 ->
#      1e-6, 200 epochs), --max_lines 3200 (fsp14's grid tops at 3200 = the q3200 cells), P-cores, W&B; retries resume from checkpoint.
# Compare on the real cells with v124 (shipped) / v133 / v137 (evaluation/eval_v137.json, current defaults).
# NEVER edit this file while unit v138 runs it.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$R/third_party/ScalePluckerNet
NAME=v138_fsp14_f8
DS=synthetic_fsp14
OUT=/mnt/crucial/scalar_datasets
PY=~/miniconda3/envs/torch5090/bin/python
exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
cd "$SPN"
if [ ! -d "$OUT/${DS}_train/packed_v1" ]; then
  echo "[$(date '+%F %T')] generating $DS"
  env OMP_NUM_THREADS=1 FSP14_BANK=$R/evaluation/fsp14_calib/bank_final.npz \
    $PY synthetic_gen.py fsp14 --name $DS --out_dir $OUT --workers 22 --n_valid 3000 --n_train 300000
  rc=$?; echo "[$(date '+%F %T')] generation exit $rc"; [ $rc -eq 0 ] || exit $rc
fi
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || ln -s "$OUT/${DS}_$s" "$SPN/dataset/${DS}_$s"; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
for try in 0 1 2 3 4 5; do
  RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
  echo "[$(date '+%F %T')] training $NAME on $DS $RESUME (attempt $try)"
  env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
    taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --max_lines 3200 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.4}
  rc=$?; echo "[$(date '+%F %T')] exit $rc"; [ $rc -eq 0 ] && break; sleep 120
done
}
main "$@"; exit
