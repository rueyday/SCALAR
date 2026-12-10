#!/usr/bin/env bash
# Ruey 2026-12-04: big UrbanVerse scenes at 6 walks each (not 12).  uv-build (run_uv.sh) is not edited while it runs: this watcher waits
# for its "phase 2" line, stops uv-build, and runs phase 2 itself with --walks 6 (same procs; done markers skip finished walks; walks
# d6..d11 already built on big scenes stay in pairs_div).  Unit uv-big6, log appended to evaluation/urbanverse/build.log.
main() {
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python; LOG=$R/evaluation/urbanverse/build.log
until grep -q "phase 2: big scenes" $LOG; do
  systemctl --user is-active -q uv-build || { echo "[$(date '+%F %T')] uv-big6: uv-build ended without phase 2" >> $LOG; exit 1; }
  sleep 30
done
systemctl --user stop uv-build
systemctl --user set-property uv-big6 MemoryMax=29G     # uv-build's cap moves here (caps must sum below the 62 GB RAM)
echo "[$(date '+%F %T')] uv-big6: uv-build stopped at phase 2; phase 2 with 6 walks per big scene, ${UV_BIG_PROCS:-3} procs" >> $LOG
cd $R/data_prep/urbanverse
$PY -u build_urbanverse.py walks --scenes all --size big --walks 6 --procs ${UV_BIG_PROCS:-3} >> $LOG 2>&1
echo "[$(date '+%F %T')] uv-big6: all phases done" >> $LOG
}
main "$@"; exit
