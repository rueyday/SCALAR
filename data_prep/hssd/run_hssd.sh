#!/usr/bin/env bash
# HSSD build: crease refs (3 angles) + HSSD_WALKS (24) diverse walks per house, resuming from the done markers.
# STALL GUARD (2026-11-30: a deadlocked MP3D render worker hung that pool for 9 h): if no new done marker appears for 90 min while
# the walks run, the pool is killed and restarted (walks in flight are redone; at most 6 restarts).  NEVER edit while unit hssd-build runs.
# Env: HSSD_SCENES (default all), HSSD_WALKS (24), HSSD_PROCS (6), MP3D_CPUS (8-15,18-23: off the trainer's P-cores).
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
LOG=${HSSD_LOG:-$R/evaluation/hssd/build.log}; mkdir -p $R/evaluation/hssd; exec >> $LOG 2>&1
cd $R/data_prep/hssd
export MP3D_CPUS=${MP3D_CPUS:-8-15,18-23}
SC=${HSSD_SCENES:-all}; W=${HSSD_WALKS:-24}; P=${HSSD_PROCS:-6}
echo "[$(date '+%F %T')] refs ($SC)"
nice -n 10 $PY -u build_hssd.py ref --scenes $SC --procs 3 || { echo "[$(date '+%F %T')] ref FAILED"; exit 1; }
for try in 0 1 2 3 4 5 6; do
  echo "[$(date '+%F %T')] walks (scenes $SC, walks $W, procs $P, cpus $MP3D_CPUS, try $try)"
  nice -n 10 $PY -u build_hssd.py walks --scenes $SC --walks $W --procs $P &
  pid=$!; stalled=0
  while kill -0 $pid 2>/dev/null; do
    sleep 120
    last=$(find $R/evaluation/hssd/pairs_div/done -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
    ref=${last:-$(date +%s)}; [ -n "$last" ] || ref=$(stat -c %Y /proc/$pid 2>/dev/null || date +%s)
    if [ $(( $(date +%s) - ${ref%.*} )) -gt 5400 ] && [ $(( $(date +%s) - $(stat -c %Y /proc/$pid) )) -gt 5400 ]; then
      echo "[$(date '+%F %T')] STALL: no walk finished in 90 min -> killing pool $pid"; pkill -TERM -P $pid; kill -TERM $pid; sleep 20
      pkill -KILL -P $pid; kill -KILL $pid 2>/dev/null; stalled=1; break
    fi
  done
  wait $pid; rc=$?
  [ $stalled = 0 ] && [ $rc = 0 ] && { echo "[$(date '+%F %T')] build done"; exit 0; }
  [ $stalled = 0 ] && { echo "[$(date '+%F %T')] build FAILED rc $rc"; exit 1; }
done
echo "[$(date '+%F %T')] build FAILED: too many stalls"; exit 1
