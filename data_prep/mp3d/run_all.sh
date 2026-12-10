#!/usr/bin/env bash
# MP3D rendered-SLAM dataset, end to end (unit mp3d-build). NEVER edit while the unit runs.
#   wait for mp3d-unbasis -> crease refs for every converted house -> mp3d_build.py (24 walks / house, 4 houses in parallel)
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $R/evaluation/mp3d/build.log 2>&1
cd $R/data_prep/mp3d
while systemctl --user is-active -q mp3d-unbasis; do sleep 30; done
H=$(ls ~/mp3d_tex | paste -sd,)
echo "[$(date '+%F %T')] crease refs for $(ls ~/mp3d_tex | wc -l) houses"
taskset -c 8-15,18-23 $PY build_crease_ref.py --houses $H --procs 4
echo "[$(date '+%F %T')] walks"
$PY mp3d_build.py --houses all --walks 24 --procs 3
echo "[$(date '+%F %T')] build done"
}
main "$@"; exit
