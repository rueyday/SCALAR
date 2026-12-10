#!/usr/bin/env bash
# v126 (2026-11-12, Ruey: "I think v124 has not converge yet based on the curve, and you continue the training"): v124_fsp11_ft_f8
# (lean K 8, v123-ep173 fine-tuned on fsp11 with v117's recipe) continued from its final epoch-60 checkpoint to epoch 150, same code
# (~/spn-f8) / data. v124's val rose steadily (41.1 -> 42.7) and flattened only once its cosine hit 1e-6 (from ~ep48): LR-limited.
# Cosine stretched T_0 61 -> 151 in a patched copy (stretch_cosine.py, base 1e-4: LR ~6.5e-5 at ep61 -> 1e-6 at 150); v124's files untouched
# (checkpoint_ep60.pth = its final). Resumes from its own checkpoint.pth if restarted. NEVER edit this file while unit v126 runs it.
#   systemd-run --user --unit v126 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v126_v124_ext150.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-f8
SRC=$SPN/output/synthetic_fsp11/v124_fsp11_ft_f8
NAME=v126_fsp11_ft_f8_ext150
DIR=$SPN/output/synthetic_fsp11/$NAME
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$DIR/checkpoint.pth
if [ ! -f "$CK" ]; then
  mkdir -p $DIR
  cp -n $SRC/best_val_checkpoint.pth $DIR/best_val_checkpoint.pth
  $PY $R/research/fullrange_sp/stretch_cosine.py $SRC/checkpoint_ep60.pth $DIR/resume_from_v124_ep60_T151.pth 150 || exit 1
  CK=$DIR/resume_from_v124_ep60_T151.pth
fi
echo "[$(date '+%F %T')] training $NAME --resume $CK"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --epochs 150 --resume "$CK" --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
