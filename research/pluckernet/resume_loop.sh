#!/bin/bash
# 2026-11-21: run a PN-trainer arm with automatic --resume after a crash (e.g. a CUDA OOM caused by another GPU user).
# Usage: resume_loop.sh <log> <python script> <args...>   (args must NOT contain --resume; it is added after the first attempt
# whenever a checkpoint exists).  Gives up after 6 crashes; waits until >= 10 GB of GPU memory is free before each retry.
LOG=$1; shift; SCRIPT=$1; shift
PY=/home/rueyday/miniconda3/envs/torch5090/bin/python
cd /home/rueyday/scale-aware-cross-modal-registration/third_party/PlueckerNet
for try in 0 1 2 3 4 5 6; do
  EXTRA=""; [ "${RESUME:-0}" = 1 ] || [ $try -gt 0 ] && EXTRA="--resume"
  echo "=== resume_loop attempt $try $(date) $EXTRA" >> $LOG
  $PY $SCRIPT "$@" $EXTRA >> $LOG 2>&1 && exit 0
  grep -q "OutOfMemoryError" <(tail -n 5 $LOG) || { echo "=== non-OOM failure, stopping" >> $LOG; exit 1; }
  until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 10000 ]; do sleep 60; done
  sleep 30
done
exit 1
