#!/bin/bash
# After the 7 extra walks have GT (make_gt_extra.sh) and the 13-walk SfM-v2 batch is done:
# convert -> quarters -> SLAM -> quarter SfM -> full-walk SfM v2 -> TLS refs -> pairs (all 20 walks).
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
until grep -q "extra GT done" test_data/spires/make_gt_extra.log 2>/dev/null; do sleep 60; done
while pgrep -f "run_sfm_v2.sh" >/dev/null; do sleep 60; done
X=$(python3 -c "import sys; sys.path.insert(0,'data_prep/outdoor'); import download_spires as d; print(' '.join(d.EXTRA))")
for w in $X; do
  J=~/datasets/oxford_spires/sequences/$w/processed/trajectory/gt-tum-ours.json
  [ -f $J ] || { echo "$w: no GT, skipped"; continue; }
  # GT QUALITY GATE: the validated walk (keble-college-02, 1.3 cm vs official) had global ICP fitness
  # 0.985 and 100% keyframes registered; walks below 0.6 / 75% are skipped rather than trusted
  python3 -c "import json,sys; d=json.load(open('$J')); sys.exit(0 if d['global_icp_fitness']>=0.6 and d['kf_icp_ok']>=0.75 else 1)" \
    || { echo "$w: GT failed the quality gate (fitness/keyframes too low), skipped"; continue; }
  [ -f test_data/spires/seq/$w/meta.json ] || python data_prep/outdoor/spires_to_tum.py $w | tail -1
done
echo "== converted $(date)"
python data_prep/outdoor/pipeline.py quarters 2>&1 | tail -2
python data_prep/outdoor/pipeline.py slam --jobs 2 2>&1 | grep -v Warn | tail -3
python data_prep/outdoor/pipeline.py sfm --jobs 2 2>&1 | grep -v Warn | tail -3
for w in $X; do research/studies/outdoor/run_sfm_v2.sh $w; done   # ONE at a time: a full-walk triangulation needs up to 17 GB
python data_prep/outdoor/pipeline.py refs 2>&1 | grep -v Warn | tail -3
echo "== inputs done $(date)"
for fe in slam sfm_lsd sfm2 best; do python data_prep/outdoor/pipeline.py pairs --frontend $fe 2>&1 | grep -v Warn; done
echo "== all done $(date)"
