#!/usr/bin/env bash
# Scores every v154 snapshot (4 self/cross pairs, ~/spn-r5k4l4) on the ScanNet++ TUNE half (554 pairs, 5 seeds) vs v124 and vs v150 at the same
# epoch -> evaluation/v154/summary.txt.  Loops forever: stop unit v154-eval when v154 is done.
R=/home/rueyday/scale-aware-cross-modal-registration; cd $R; E=$R/evaluation/v154; PY=~/miniconda3/envs/torch5090/bin/python
D=$HOME/spn-r5k4l4/output/synthetic_fsp13/v154_fsp13_r5k4_l4
exec >> $E/eval.log 2>&1
while true; do
  did=0
  for f in $(ls $D/checkpoint_ep*.pth 2>/dev/null | sort -V); do
    t=v154_$(basename $f .pth | sed 's/checkpoint_//'); [ -s $E/res/$t.json ] && continue
    echo "[$(date '+%F %T')] eval $t"
    CELLS=ScanNet++ SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
      $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/$t.json.tmp --ckpt $t=$f@$HOME/spn-r5k4l4/lib/model.py > $E/res/$t.log 2>&1 \
      && mv $E/res/$t.json.tmp $E/res/$t.json && $PY $E/row.py $t >> $E/summary.txt
    did=1; break
  done
  [ $did = 0 ] && sleep 600
done
