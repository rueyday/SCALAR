#!/bin/bash
# v135_fsp11_f8g (2026-11-20, Ruey: "within each bin encode based on the affine Grassmannian", "center per bin", "if the results are good
# launch the training"): lean K 8 + BIN-CENTRED GRAFF features (encoder 'ordinal_f8g', 328 inputs; code ~/spn-graff/lib/model.py,
# screen in evaluation/graff_screen/analyse.txt).  FROM SCRATCH on fsp11, train.py defaults (cosine 5e-4 -> 1e-6, 200 ep) = v129 with the Graff encoder (v129: strict 571 / rot<5 806).
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-graff
DS=synthetic_fsp11
NAME=v135_fsp11_f8g
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$LOG" 2>&1
CK=$SPN/output/$DS/$NAME/checkpoint.pth
START=""; [ -f "$CK" ] && START="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $START (code $(pwd))"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 200 --max_lines 4000 $START --gpu_mem_frac ${GPU_FRAC:-0.35}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"
