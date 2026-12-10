#!/usr/bin/env bash
# Full Replica build: crease refs (3 angles) + 48 diverse walks per scene; resumes from the done markers. Runs NEXT TO a training:
# CPUs off the trainer's P-cores (0-7,16,17), REPLICA_PROCS scenes in parallel (default 4). NEVER edit while unit replica-build runs.
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $R/evaluation/replica/build.log 2>&1
cd $R/data_prep/replica
export MP3D_CPUS=${MP3D_CPUS:-8-15,18-23}
echo "[$(date '+%F %T')] refs"
$PY -u build_replica.py ref --scenes all --procs 2 || { echo "[$(date '+%F %T')] ref FAILED"; exit 1; }
echo "[$(date '+%F %T')] walks (procs ${REPLICA_PROCS:-4}, cpus $MP3D_CPUS)"
nice -n 10 $PY -u build_replica.py walks --scenes all --walks 48 --procs ${REPLICA_PROCS:-4} || { echo "[$(date '+%F %T')] build FAILED"; exit 1; }
echo "[$(date '+%F %T')] build done"
