#!/usr/bin/env bash
# Scores every snapshot of the v150 chain (v150 / v151 / v152, research/fullrange_sp/runs/v150_r5k4_chain.sh) on the ScanNet++ TUNE half
# (554 pairs, 5 seeds) vs v124 (res/v124.json) -> evaluation/v150/summary.txt.  Loops forever: stop unit v150-eval when the chain is done.
R=/home/rueyday/scale-aware-cross-modal-registration; cd $R; E=$R/evaluation/v150; PY=~/miniconda3/envs/torch5090/bin/python
O=$R/third_party/ScalePluckerNet/output
exec >> $E/eval.log 2>&1
while true; do
  did=0
  for f in $(ls $O/synthetic_fsp13/v150_fsp13_r5k4/checkpoint_ep*.pth $O/synthetic_fsp11/v151_fsp11_ft_r5k4/checkpoint_ep*.pth \
               $O/synthetic_hm3d/v152_hm3d_ft_r5k4/checkpoint_ep*.pth 2>/dev/null); do
    t=$(basename $(dirname $f) | cut -d_ -f1)_$(basename $f .pth | sed 's/checkpoint_//'); [ -s $E/res/$t.json ] && continue
    echo "[$(date '+%F %T')] eval $t"
    CELLS=ScanNet++ SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
      $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/$t.json.tmp --ckpt $t=$f > $E/res/$t.log 2>&1 \
      && mv $E/res/$t.json.tmp $E/res/$t.json && $PY $E/row.py $t >> $E/summary.txt
    did=1; break
  done
  [ $did = 0 ] && sleep 600
done
