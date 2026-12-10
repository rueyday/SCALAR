#!/usr/bin/env bash
# v140 (2026-11-27, Ruey: "make a new synthetic dataset with distribution according to this dataset", "then launch the best encoder
# that follow this distribution (fine if a bit overfitted)"):
#   1. generate synthetic_fsp15 (synthetic_gen.py fsp15 = fsp14's empirical factor bank REFITTED to the settled evaluation set:
#      evaluation/fsp15_calib/bank_final.npz; 3k valid + 300k train, 16 workers) to /mnt/crucial/scalar_datasets, symlinks in dataset/;
#   2. FINE-TUNE the shipped v124 (lean K 8, main checkout) on it with v117/v124's recipe: --init_from (weights only), cosine
#      1e-4 -> 1e-6, 60 epochs, --max_lines 3200 (fsp15's grid tops at 3200). Fine-tune, not from scratch: from-scratch on the
#      cell-matched fsp14 (v138) was far below v124 (strict 420 vs 680), and every gain so far came from the fine-tune chain.
# Retries resume from its own checkpoint. NEVER edit this file while unit v140 runs it.
#   systemd-run --user --unit v140 -p MemoryMax=24G -p Nice=10 -p OOMPolicy=continue bash research/fullrange_sp/runs/v140_fsp15_ft.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$R/third_party/ScalePluckerNet
NAME=v140_fsp15_ft_f8
DS=synthetic_fsp15
OUT=/mnt/crucial/scalar_datasets
INIT=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
PY=~/miniconda3/envs/torch5090/bin/python
exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
cd "$SPN"
if [ ! -d "$OUT/${DS}_train/packed_v1" ]; then
  echo "[$(date '+%F %T')] generating $DS"
  env OMP_NUM_THREADS=1 FSP15_BANK=$R/evaluation/fsp15_calib/bank_final.npz \
    $PY synthetic_gen.py fsp15 --name $DS --out_dir $OUT --workers 16 --n_valid 3000 --n_train 300000
  rc=$?; echo "[$(date '+%F %T')] generation exit $rc"; [ $rc -eq 0 ] || exit $rc
fi
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || ln -s "$OUT/${DS}_$s" "$SPN/dataset/${DS}_$s"; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
for try in 0 1 2 3; do
  START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
  echo "[$(date '+%F %T')] training $NAME on $DS $START (attempt $try)"
  env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
    taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 60 --lr 1e-4 --max_lines 3200 $START \
    --gpu_mem_frac ${GPU_FRAC:-0.4}
  rc=$?; echo "[$(date '+%F %T')] exit $rc"; [ $rc -eq 0 ] && break; sleep 120
done
}
main "$@"; exit
