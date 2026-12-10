#!/usr/bin/env bash
# Scores every v146 snapshot (v124 fine-tuned on synthetic_hm3d) on the ScanNet++ TUNE half (5 seeds, cell presets) vs v124
# -> evaluation/v146/summary.txt.  Loops until stopped.  NEVER edit while unit v146-eval runs.
main() {
R=/home/rueyday/scale-aware-cross-modal-registration; PY=~/miniconda3/envs/torch5090/bin/python; E=$R/evaluation/v146
D=$R/third_party/ScalePluckerNet/output/synthetic_hm3d/v146_hm3d_ft_lr3e5
cd $R; exec >> $E/eval.log 2>&1
while true; do
  did=0
  for f in $(ls $D/checkpoint_ep*.pth 2>/dev/null | sort -V); do
    t=v146_$(basename $f .pth | sed 's/checkpoint_//'); [ -s $E/res/$t.json ] && continue
    echo "[$(date '+%F %T')] eval $t"
    CELLS=ScanNet++ SCANNET_PAIRS=evaluation/pairs_gt/scannetpp_crease_q3200_tune GPU_MEM_FRAC=0.12 \
      $PY baselines/eval_matchers_real.py --seeds 5 --out $E/res/$t.json.tmp --ckpt $t=$f > $E/res/$t.log 2>&1 \
      && mv $E/res/$t.json.tmp $E/res/$t.json && $PY $E/row.py $t >> $E/summary.txt
    did=1; break
  done
  [ $did = 0 ] && sleep 300
done
}
main "$@"; exit
