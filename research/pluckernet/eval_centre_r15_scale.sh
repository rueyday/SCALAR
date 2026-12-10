#!/bin/bash
# After pn_sem3d_se3_centre_r15_s05to10: top-200 on the 288 Semantic3D pairs, rotations x1.5, half the signs flipped, cloud 2 at fixed
# scales 10^L; PN centred + largest canon trained on 0.5-10 vs the same without scale training, and our v124 fine-tuned on Semantic3D.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q pn_sem3d_se3_centre_r15_s05to10; do sleep 60; done
O=third_party/PlueckerNet/output/semantic3D; S=third_party/ScalePluckerNet/output/semantic3D; PY=$HOME/miniconda3/envs/torch5090/bin/python
for L in 0 -0.5 -1 -1.3 -2 0.5 1 1.3 2; do
  $PY -u research/pluckernet/eval_sem3d.py --rot_scale 1.5 --flip 0.5 --seeds 1 --scale_level=$L \
    --ckpt pn_s05to10=pncentre:$O/pn_sem3d_se3_centre_r15_s05to10/best_val_checkpoint.pth \
    --ckpt pn_s1=pncentre:$O/pn_sem3d_se3_centre_r15_largest/best_val_checkpoint.pth \
    --ckpt ours_v124ft=spn:$S/spn_sem3d_v124ft/best_val_checkpoint.pth \
    --out evaluation/pluckernet/centre_r15_scale/L$L.json
done
