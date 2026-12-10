#!/usr/bin/env bash
# Replica pilot: crease refs + 2 walks for office0 / room0 (low priority). NEVER edit while unit replica-pilot runs.
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $R/evaluation/replica/pilot.log 2>&1
cd $R/data_prep/replica
echo "[$(date '+%F %T')] pilot start"
$PY -u build_replica.py ref --scenes office0,room0 --procs 2 || { echo "ref FAILED"; exit 1; }
$PY -u build_replica.py walks --scenes office0,room0 --walks 2 --procs 2 || { echo "walks FAILED"; exit 1; }
echo "[$(date '+%F %T')] pilot done"
