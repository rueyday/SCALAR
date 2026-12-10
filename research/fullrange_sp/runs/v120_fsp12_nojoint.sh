#!/usr/bin/env bash
# v120 (2026-11-08): ENCODER ABLATION -- v118 minus the 13 joint terms per shell (Ruey 2026-11-08: "quit v118 and launch a training from
# scratch without the joint", "train it to 100", "so we can compare to v118").  Code = ~/spn-nojoint (a copy of the main checkout's
# third_party/ScalePluckerNet with lib/model.py's joint terms removed: 14 x 8 = 112 inputs, MLP 112->256->256->128, tag
# ordinal_f4t_nojoint; features verified = the shipped ones minus the joint columns, exactly Sim(3)/sign invariant).  The shipped model
# and main checkout are untouched.  Recipe = v118 exactly (train.py defaults: cosine 5e-4 -> 1e-6 over 200 epochs x 32000 pairs,
# synthetic_fsp12, --max_lines 3200), STOPPED at the point v118 was stopped (log "Epoch 102,": v118 best ep100, last checkpoint
# epoch 101), so both runs share the same LR trajectory and are compared checkpoint for checkpoint.
# 2026-11-09 (Ruey: "v120 is not done run it to 200"): resumed from epoch 102 to the end of the 200-epoch schedule; the stop is now
# optional (STOP_EPOCH=102 restores the old auto-stop).  The comparison checkpoint at v118's stop point = checkpoint_ep101.pth.
#   systemd-run --user --unit v120 -p MemoryMax=26G -p OOMPolicy=continue -p WorkingDirectory=$PWD bash $PWD/research/fullrange_sp/runs/v120_fsp12_nojoint.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
SPN=$HOME/spn-nojoint
DS=synthetic_fsp12
NAME=v120_fsp12_nojoint
LOG=$R/evaluation/fullrange_sp/$NAME.log
PY=~/miniconda3/envs/torch5090/bin/python
STOP_EPOCH=${STOP_EPOCH:-}               # empty = run the full schedule
STOP_AT="Epoch $STOP_EPOCH,"
STOP_RE="^[0-9/]+ [0-9:]+ Epoch $STOP_EPOCH,"     # the trainer's own line only (not this script's messages)
cd "$SPN"
exec >> "$LOG" 2>&1
if [ -n "$STOP_EPOCH" ] && grep -qE "$STOP_RE" "$LOG"; then echo "[$(date '+%F %T')] already reached '$STOP_AT'"; exit 0; fi
CK=$SPN/output/$DS/$NAME/checkpoint.pth
RESUME=""; [ -f "$CK" ] && RESUME="--resume $CK"
echo "[$(date '+%F %T')] training $NAME on $DS $RESUME (code $(pwd)), stop at '${STOP_EPOCH:-end of schedule}'"
env WANDB=1 WANDB_PROJECT=scalepluckernet PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
  $PY train.py --dataset $DS --name $NAME --max_lines 3200 $RESUME --gpu_mem_frac ${GPU_FRAC:-0.6} &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ -n "$STOP_EPOCH" ] && grep -qE "$STOP_RE" "$LOG"; then sleep 20; echo "[$(date '+%F %T')] reached '$STOP_AT' (= v118's stop point): stopping"; kill -INT $P; sleep 30; kill $P 2>/dev/null; break; fi
  sleep 30
done
wait $P; echo "[$(date '+%F %T')] exit $?"
