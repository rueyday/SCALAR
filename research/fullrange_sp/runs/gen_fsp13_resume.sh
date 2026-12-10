#!/usr/bin/env bash
# The fsp13 generator slows the running trainings ~60% even at nice 19 on the E-cores (shared power / memory budget: steps
# 0.61 s without it vs ~1.0 s with it, 2026-11-09 20:00-20:11), and Ruey asked "don't affect the training".  The valid split
# (3k) finished before that was noticed; the train split (300k) is deferred: this unit waits until v120 and v121 are both
# inactive, then starts gen_fsp13.sh with 22 workers (it skips the finished valid split; shards are resumable).
#   systemd-run --user --unit gen-fsp13-resume -p MemoryMax=200M bash $PWD/research/fullrange_sp/runs/gen_fsp13_resume.sh
R=$(cd "$(dirname "$0")/../../.." && pwd)
while systemctl --user is-active -q v120 || systemctl --user is-active -q v121; do sleep 60; done
echo "[$(date '+%F %T')] v120 and v121 finished: starting the train split (22 workers)" >> $R/evaluation/gen_fsp13.log
systemctl --user reset-failed gen-fsp13 2>/dev/null
systemd-run --user --unit gen-fsp13 -p MemoryMax=12G -p OOMPolicy=continue -p WorkingDirectory=$R \
  --setenv=WORKERS=22 bash $R/research/fullrange_sp/runs/gen_fsp13.sh
