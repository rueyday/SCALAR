#!/usr/bin/env bash
# v127 (2026-11-12, Ruey: "also launch another training from scratch (to make sure the distribution is good when train from scratch)", then
# "for the model from scratch I think a more aggressive LR could help, maybe try that for 20 epochs and leave it if it's good"): PEAK LR 1e-3 (default 5e-4;
# the 5e-4 start ran 2 min, kept in output/synthetic_fsp11/v127_fsp11_f8/aborted_lr5e-4/).
# lean encoder K 8 (~/spn-f8, tag ordinal_f8) FROM SCRATCH on synthetic_fsp11 (v117's data), train.py defaults except --lr 1e-3 (cosine 1e-3 -> 1e-6,
# 200 epochs x 32000 pairs), cap 4000 -- vs v123 (same code, fsp13) only the data differs; vs v124/v126 no fsp13 pre-training.
# Resumes from its own checkpoint.pth if restarted. NEVER edit this file while unit v127 runs it (bash reads scripts incrementally; the
# main() wrapper below makes bash parse the whole file first anyway).
#   systemd-run --user --unit v127 -p MemoryMax=24G -p OOMPolicy=continue bash research/fullrange_sp/runs/v127_fsp11_f8_lr1e3.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-f8
NAME=v127_fsp11_f8_lr1e3
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$R/evaluation/fullrange_sp/$NAME.log" 2>&1
CK=$SPN/output/synthetic_fsp11/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on synthetic_fsp11 $RESUME"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  taskset -c 0-7,16,17 $PY train.py --dataset synthetic_fsp11 --name $NAME --max_lines 4000 --lr 1e-3 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.45}
echo "[$(date '+%F %T')] exit $?"
}
main "$@"; exit
