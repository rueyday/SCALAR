#!/usr/bin/env bash
# Full HM3D build (2026-11-30, Ruey: "make sure to start render and building the map when the download is done"): waits for the train
# tar to be extracted (hm3d-fetch writes /mnt/crucial/hm3d/train.extracted) and for the pilot unit to end, then crease refs per house,
# then HM3D_WALKS (12) diverse walks per house with HM3D_PROCS (12) houses in parallel. Resumes from the done markers.
# STALL GUARD: no new done marker for 90 min -> the pool is killed and restarted (a deadlocked render hung the MP3D pool 9 h).
# Runs with systemd Restart=on-failure (an OOM kill restarts it). NEVER edit while unit hm3d-build runs.
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $R/evaluation/hm3d/build.log 2>&1
cd $R/data_prep/hm3d
export MP3D_CPUS=${MP3D_CPUS:-0-23}
W=${HM3D_WALKS:-12}; P=${HM3D_PROCS:-12}
while [ ! -f /mnt/crucial/hm3d/train.extracted ] || systemctl --user is-active -q hm3d-pilot; do sleep 120; done
echo "[$(date '+%F %T')] refs ($(ls /mnt/crucial/hm3d/train | wc -l) train + $(ls /mnt/crucial/hm3d/val | wc -l) val houses)"
# refs are built per house inside the walk pool (2026-11-30), no separate phase
for try in 0 1 2 3 4 5 6; do
  echo "[$(date '+%F %T')] walks (walks $W, procs $P, cpus $MP3D_CPUS, try $try)"
  nice -n 10 $PY -u build_hm3d.py walks --houses all --walks $W --procs $P &
  pid=$!; stalled=0
  while kill -0 $pid 2>/dev/null; do
    sleep 120
    last=$(find $R/evaluation/hm3d/pairs_div/done -type f -newermt '-90 minutes' 2>/dev/null | head -1)
    if [ -z "$last" ] && [ $(( $(date +%s) - $(stat -c %Y /proc/$pid) )) -gt 5400 ]; then
      echo "[$(date '+%F %T')] STALL: no walk finished in 90 min -> killing pool $pid"; pkill -TERM -P $pid; kill -TERM $pid; sleep 20
      pkill -KILL -P $pid; kill -KILL $pid 2>/dev/null; stalled=1; break
    fi
  done
  wait $pid; rc=$?
  [ $stalled = 0 ] && [ $rc = 0 ] && { echo "[$(date '+%F %T')] build done"; exit 0; }
  [ $stalled = 0 ] && { echo "[$(date '+%F %T')] build FAILED rc $rc"; exit 1; }
done
echo "[$(date '+%F %T')] build FAILED: too many stalls"; exit 1
