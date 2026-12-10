#!/usr/bin/env bash
# Fast real-data proxy for the hp_mp3d arms: every checkpoint_ep<e>.pth of output/synthetic_mp3d2/hp_* on the ScanNet++ TUNE half
# (evaluation/pairs_gt/scannetpp_crease_q3200_tune: crease q3200 pairs of the even-indexed sorted scenes, as solver_tune), 5 seeds,
# cell presets; v124 evaluated once in the same way.  Rows -> evaluation/hp_mp3d/summary.txt.  The TEST half stays untouched for the winner.
main() {
set -uo pipefail
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; E=$R/evaluation/hp_mp3d; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $E/eval.log 2>&1; cd $R
ev() {   # tag ckpt
  [ -s $E/res/$1.json ] && return 0; mkdir -p $E/res
  echo "[$(date '+%F %T')] eval $1"
  CELLS=ScanNet++ SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
    $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/$1.json.tmp --ckpt $1=$2 > $E/res/$1.log 2>&1 && mv $E/res/$1.json.tmp $E/res/$1.json
  $PY $E/row.py $1 >> $E/summary.txt
}
ev v124 $SPN/output/synthetic_fsp11/v124_fsp11_ft_f8/best_val_checkpoint.pth
while true; do
  did=0
  for f in $(ls $SPN/output/synthetic_mp3d2/hp_*/checkpoint_ep*.pth 2>/dev/null | sort -V); do
    t=$(basename $(dirname $f))_$(basename $f .pth | sed 's/checkpoint_//')
    [ -s $E/res/$t.json ] && continue
    ev $t $f; did=1; break
  done
  [ $did = 0 ] && sleep 120
done
}
main "$@"; exit
