#!/usr/bin/env bash
# v139 (2026-11-24): FINE-TUNE of v137_mix_hyb (hybrid encoder: lean K 8 shells + edge branch, tag ordinal_f8_edge, best_val ep188
# = evaluation/v123_mid/v137_best.pth) on synthetic_fsp11 with v124's recipe EXACTLY (v117's: --init_from = weights only, fresh
# optimizer, cosine 1e-4 -> 1e-6 over 60 epochs x 32000 pairs, cap 4000).  Ruey 2026-11-24: "Fine-tune v137 on fsp11 with v124's
# recipe ... the fair hybrid-vs-shipped comparison" -- v137 (612 strict) tied v133 (627) but both from-scratch runs sit below the
# fine-tune chain v124 (683).  Code = ~/spn-hyb.  Runs in parallel with v138.  Resumes from its own checkpoint if restarted.
# NEVER edit this file while unit v139 runs it.
#   systemd-run --user --unit v139 -p MemoryMax=20G -p OOMPolicy=continue -p WorkingDirectory=... bash research/fullrange_sp/runs/v139_fsp11_ft_hyb.sh
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration
SPN=$HOME/spn-hyb
DS=synthetic_fsp11
NAME=v139_fsp11_ft_hyb
INIT=$R/evaluation/v123_mid/v137_best.pth
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
cd "$SPN"; exec >> "$LOG" 2>&1
for s in train valid; do [ -e "$SPN/dataset/${DS}_$s" ] || { echo "dataset/${DS}_$s missing; not training"; exit 1; }; done
CK=$SPN/output/$DS/$NAME/checkpoint.pth
for try in 0 1 2 3 4 5; do
  START="--init_from $INIT"; [ -f "$CK" ] && START="--resume $CK"
  echo "[$(date '+%F %T')] training $NAME on $DS $START (code $(pwd), attempt $try)"
  env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
    taskset -c 0-7,16,17 $PY train.py --dataset $DS --name $NAME --epochs 60 --lr 1e-4 --max_lines 4000 $START --gpu_mem_frac ${GPU_FRAC:-0.4}
  rc=$?; echo "[$(date '+%F %T')] exit $rc"; [ $rc -eq 0 ] && break; sleep 120
done
}
main "$@"; exit
