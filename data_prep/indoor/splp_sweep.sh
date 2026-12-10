#!/bin/bash
# splp_sweep.sh — build every ScanNet++/NCLT mono line map under several
# Structure-PLP-SLAM feature/initializer settings, then validate each build.
#
# One variant at a time, JOBS sequences in parallel inside it. Every variant gets
# its own map directory and its own rows in the shared CSV, so nothing is
# overwritten and the picker can compare like for like.
set -u
R=/home/rueyday/scale-aware-cross-modal-registration
cd $R
VARIANTS=${VARIANTS:-"base lowtex easyinit dense"}
JOBS=${JOBS:-5}
CSV=$R/evaluation/splp_sweep.csv
LOG=$R/evaluation/splp_sweep.log
rm -f "$CSV"
exec >>"$LOG" 2>&1
echo "=========== sweep start $(date '+%F %T')  variants=[$VARIANTS] jobs=$JOBS"
for v in $VARIANTS; do
  echo "########## variant $v  $(date '+%F %T')"
  SPLP_JOBS=$JOBS SPLP_CFG=$R/evaluation/configs_splp_$v \
    SPLP_OUT=$R/evaluation/mono_maps/SPLP_$v bash data_prep/indoor/run_splp_maps.sh
  echo "---------- validating $v  $(date '+%F %T')"
  SPLP_MAPS=$R/evaluation/mono_maps/SPLP_$v \
    python3 data_prep/indoor/validate_splp_maps.py --csv "$CSV" --tag "$v"
done
echo "########## picking best  $(date '+%F %T')"
python3 data_prep/indoor/splp_pick_best.py --csv "$CSV"
echo "=========== sweep done $(date '+%F %T')"
