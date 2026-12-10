#!/bin/bash
# After spn_sem3d_fair_scratch: top-200 (rotation x1.5, 50% flips) at a few scales, its best checkpoint vs the older from-scratch run (spn_sem3d_f8).
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q spn_sem3d_fair_scratch; do sleep 30; done
S=third_party/ScalePluckerNet/output/semantic3D; PY=$HOME/miniconda3/envs/torch5090/bin/python
for L in 0 -1 -2 1; do
  $PY -u research/pluckernet/eval_sem3d.py --rot_scale 1.5 --flip 0.5 --seeds 1 --scale_level=$L \
    --ckpt ours_fair_scratch=spn:$S/spn_sem3d_fair_scratch/best_val_checkpoint.pth \
    --ckpt ours_f8_scratch_old=spn:$S/spn_sem3d_f8/best_val_checkpoint.pth \
    --out evaluation/pluckernet/centre_r15_scale/ours_scratch_L$L.json
done
