#!/bin/bash
# Full-walk SfM v2: vocab-tree LOOP DETECTION + GLOMAP global mapping (Blenheim-02: ATE 45 m -> 4.8 cm),
# then multi-view LSD triangulation.  Usage: research/studies/outdoor/run_sfm_v2.sh <walk> [<walk> ...]
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
for w in "$@"; do
  out=test_data/spires/sfm_v2/$w
  [ -f $out/lines_lsd.npz ] && { echo "$w skip"; continue; }
  [ -f $out/poses_tum.txt ] || python research/studies/sfm_frontend/sfm_poses.py test_data/spires/seq/$w $out --stride 6 --loop --mapper global > test_data/spires/sfm_v2/$w.sfm.log 2>&1
  # memory grows with the number of posed frames: Bodleian-01 (~2200 frames) OOM-killed a 24 GB unit on
  # 2026-10-15, Christ Church 04 (~980 frames) was OOM-killed too, so the cap is 700 (Bodleian at 706 peaked at 11.8 GB).
  nf=$(grep -vc '^#' $out/poses_tum.txt 2>/dev/null); fs=$(( (nf + ${MAXF:-700} - 1) / ${MAXF:-700} )); [ $fs -lt 1 ] && fs=1
  [ -f $out/poses_tum.txt ] && python research/studies/sfm_frontend/triangulate_lines.py test_data/spires/seq/$w $out/poses_tum.txt $out/lines_lsd.npz \
       --detector lsd --min_px 25 --window 4 --max_cand 4 --frame_stride $fs > $out/tri_lsd.log 2>&1
  echo "$w $(cat $out/sfm.json 2>/dev/null | tr -d '\n ' | cut -c1-200)"
done
