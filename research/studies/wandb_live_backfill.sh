#!/bin/bash
# Push new epochs of a live training run into wandb every INTERVAL seconds.
#
# WHY this instead of just setting WANDB=1: the trainer only opens a wandb run
# at STARTUP, so a run launched without WANDB=1 (easy -- it is opt-in and half
# the launchers omit it) cannot be attached to later without restarting and
# losing progress. TensorBoard is always on, and wandb_backfill derives the run
# id from the run NAME, so re-running it UPDATES the same chart. That makes a
# periodic backfill equivalent to live logging, with no restart.
set -u
cd /home/rueyday/scale-aware-cross-modal-registration
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
RUN=${1:-v73_local2}
INTERVAL=${2:-600}
while pgrep -f "train.py --dataset .* --name $RUN" >/dev/null 2>&1 \
   || pgrep -f "train.py .*$RUN" >/dev/null 2>&1; do
  python research/studies/wandb_backfill.py "$RUN" >/dev/null 2>&1 \
    && echo "[$(date '+%F %T')] backfilled $RUN" \
    || echo "[$(date '+%F %T')] backfill FAILED for $RUN"
  sleep "$INTERVAL"
done
python research/studies/wandb_backfill.py "$RUN" >/dev/null 2>&1
echo "[$(date '+%F %T')] $RUN no longer training; final backfill done"
