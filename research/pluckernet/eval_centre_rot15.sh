#!/bin/bash
# After the two r15 runs: top-200 on the 288 Semantic3D pairs with each GT rotation x1.5 (same as their training/validation),
# stored signs and 50% flipped; released weights (stored signs, no rule) for reference.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q pn_sem3d_se3_centre_r15_largest || systemctl --user is-active -q pn_sem3d_se3_centre_r15_x; do sleep 60; done
O=third_party/PlueckerNet/output/semantic3D; PY=$HOME/miniconda3/envs/torch5090/bin/python
for f in 0 0.5; do
  $PY -u research/pluckernet/eval_sem3d.py --rot_scale 1.5 --flip $f --seeds 1 \
    --ckpt released_storedsigns=pnraw:$O/preTrained/best_val_checkpoint.pth \
    --ckpt r15_centre_largest=pncentre:$O/pn_sem3d_se3_centre_r15_largest/best_val_checkpoint.pth \
    --ckpt r15_centre_x=pncentrex:$O/pn_sem3d_se3_centre_r15_x/best_val_checkpoint.pth \
    --out evaluation/pluckernet/centre_rot15_flip$f.json
done
