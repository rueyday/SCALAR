#!/bin/bash
# After pn_sem3d_se3_centre_x finishes: top-200 on the 288 Semantic3D pairs, half the signs randomly flipped (real-map regime;
# the hemisphere models are flip-invariant), centred + largest-component vs centred + paper d_x > 0, + the released weights.
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q pn_sem3d_se3_centre_x; do sleep 60; done
O=third_party/PlueckerNet/output/semantic3D; PY=$HOME/miniconda3/envs/torch5090/bin/python
for f in 0 0.5; do
  $PY -u research/pluckernet/eval_sem3d.py --flip $f --seeds 1 \
    --ckpt released_storedsigns=pnraw:$O/preTrained/best_val_checkpoint.pth \
    --ckpt centre_largest=pncentre:$O/pn_sem3d_se3_centre/best_val_checkpoint.pth \
    --ckpt centre_x=pncentrex:$O/pn_sem3d_se3_centre_x/best_val_checkpoint.pth \
    --out evaluation/pluckernet/centre_signrules_flip$f.json
done
