#!/bin/bash
# GT for the 7 Spires walks without gt-tum: waits for each walk's cam0 images (download_spires.py), then
# data_prep/outdoor/make_gt.py.  Validated on keble-college-02 against the official GT: 1.3 cm median / 2.7 cm p90.
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
LOG=~/datasets/oxford_spires/download_extra.log
for w in $(python3 -c "import sys; sys.path.insert(0,'data_prep/outdoor'); import download_spires as d; print(' '.join(d.EXTRA))"); do
  until tr '\r' '\n' < $LOG | grep -q "$w extracted\|$w images present"; do sleep 60; done
  [ -f ~/datasets/oxford_spires/sequences/$w/processed/trajectory/gt-tum-ours.json ] && { echo "$w skip"; continue; }
  python data_prep/outdoor/make_gt.py $w 2>&1 | grep -v Warn | tail -1
done
echo "== extra GT done $(date)"
