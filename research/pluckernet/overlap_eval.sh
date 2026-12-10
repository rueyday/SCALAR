#!/bin/bash
# Top-200 (rotation x1.5, 50% flips, 1x) of every finished shell-overlap arm, each with its own overlap.
cd "$(dirname "$0")/../.."
S=third_party/ScalePluckerNet/output/semantic3D; PY=$HOME/miniconda3/envs/torch5090/bin/python
for a in "0 0 spn_sem3d_fair_scratch" "0 1 spn_sem3d_ov0_s1" "0.1 0 spn_sem3d_ov0.1_s0" "0.1 1 spn_sem3d_ov0.1_s1" "0.25 0 spn_sem3d_ov0.25_s0" \
         "0.25 1 spn_sem3d_ov0.25_s1" "0.5 0 spn_sem3d_ov0.5_s0" "0.5 1 spn_sem3d_ov0.5_s1"; do
  set -- $a; [ -f $S/$3/best_val_checkpoint.pth ] || continue
  SPN_OVERLAP=$1 OMP_NUM_THREADS=2 $PY -u research/pluckernet/shell_overlap.py eval --rot_scale 1.5 --flip 0.5 --seeds 1 \
    --ckpt ov$1_s$2=spn:$S/$3/best_val_checkpoint.pth --out evaluation/pluckernet/overlap/top200_ov$1_s$2.json
done
