#!/usr/bin/env bash
# Stops uv-build as soon as its run_uv.sh logs "phase 2: big scenes" (uv-big6-now already builds them).  Unit uv-p1-stop.
LOG=/home/rueyday/scale-aware-cross-modal-registration/evaluation/urbanverse/build.log
until grep -q "phase 2: big scenes" $LOG; do systemctl --user is-active -q uv-build || exit 0; sleep 2; done
systemctl --user stop uv-build
echo "[$(date '+%F %T')] uv-p1-stop: phase 1 finished; uv-build stopped before its own phase 2 (uv-big6-now runs the big scenes)" >> $LOG
