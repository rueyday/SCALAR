#!/usr/bin/env bash
# 2026-12-04 17:30 (Ruey: "focus on the outdoor"): phase 1 is down to ONE straggler task (uv21619bc04 crease 50, ~11 h on 1 CPU, the
# CraftBench-scene-8 pathology), so the big scenes start NOW instead of waiting: replaces the waiting uv-big6 (stopped, never ran).
# Unit uv-big6-now: big UrbanVerse scenes, 6 walks each, 3 procs (done markers skip finished walks).  Unit uv-p1-stop (uv_p1_stop.sh)
# stops uv-build the moment it reaches its own phase 2, so phase 2 never runs twice.  Log appended to evaluation/urbanverse/build.log.
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python; LOG=$R/evaluation/urbanverse/build.log
echo "[$(date '+%F %T')] uv-big6-now: phase 2 (big scenes, 6 walks, ${UV_BIG_PROCS:-3} procs) started early, alongside uv-build's last phase-1 task" >> $LOG
cd $R/data_prep/urbanverse
$PY -u build_urbanverse.py walks --scenes all --size big --walks 6 --procs ${UV_BIG_PROCS:-3} >> $LOG 2>&1
echo "[$(date '+%F %T')] uv-big6-now: all phases done" >> $LOG
