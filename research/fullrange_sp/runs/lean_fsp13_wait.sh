#!/usr/bin/env bash
# Waits for the fsp13 train split (unit gen-fsp13), then starts v122 (K 4) and v123 (K 8) -- see lean_fsp13.sh.  Unit: lean-fsp13-wait.
R=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=/mnt/crucial/scalar_datasets/synthetic_fsp13_train
L=$R/evaluation/fullrange_sp/lean_fsp13_wait.log
echo "[$(date '+%F %T')] waiting for gen-fsp13" >> $L
while systemctl --user is-active -q gen-fsp13 || systemctl --user is-active -q gen-fsp13-resume; do sleep 60; done
if [ ! -d $OUT/packed_v1 ] || ! grep -q "exit 0" $R/evaluation/gen_fsp13.log; then
  echo "[$(date '+%F %T')] fsp13 train split NOT complete -- not starting the trainings" >> $L; exit 1; fi
for K in 4 8; do
  U=$([ $K = 4 ] && echo v122 || echo v123)
  systemctl --user reset-failed $U 2>/dev/null
  systemd-run --user --unit $U -p MemoryMax=28G -p OOMPolicy=continue -p WorkingDirectory=$R bash $R/research/fullrange_sp/runs/lean_fsp13.sh $K >> $L 2>&1
  echo "[$(date '+%F %T')] started $U (K=$K)" >> $L
  sleep 120
done
