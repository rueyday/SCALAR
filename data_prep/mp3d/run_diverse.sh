#!/usr/bin/env bash
# DIVERSE MP3D rendered-SLAM set, end to end (unit mp3d-div-build). NEVER edit while the unit runs.
#   wait for the 25 / 50 deg crease references (unit mp3d-crease-var) -> build_diverse.py (48 walks / house, 6 houses in parallel)
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $R/evaluation/mp3d/build_div.log 2>&1
cd $R/data_prep/mp3d
while systemctl --user is-active -q mp3d-crease-var; do sleep 30; done
grep -q "crease variants done" $R/evaluation/mp3d/crease_var.log || { echo "crease variants missing"; exit 1; }
echo "[$(date '+%F %T')] diverse walks"
MP3D_CPUS=0-23 $PY build_diverse.py --houses all --walks 48 --procs ${MP3D_PROCS:-8} || { echo "[$(date '+%F %T')] build FAILED"; exit 1; }
echo "[$(date '+%F %T')] build done"
}
main "$@"; exit
