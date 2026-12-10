#!/bin/bash
# PlueckerNet on Semantic3D (top-200) with a random fraction of line signs flipped in both maps; no fix vs hemisphere fixes.
cd "$(dirname "$0")/../.."
O=third_party/PlueckerNet/output/semantic3D; PY=$HOME/miniconda3/envs/torch5090/bin/python
for f in 0 0.1 0.2 0.3 0.4 0.5; do
  echo "=== flip $f"
  $PY -u research/pluckernet/eval_sem3d.py --flip $f --seeds 1 \
    --ckpt released_nofix=pnraw:$O/preTrained/best_val_checkpoint.pth \
    --ckpt released_hemi_x=pnx:$O/preTrained/best_val_checkpoint.pth \
    --ckpt released_hemi_max=$O/preTrained/best_val_checkpoint.pth \
    --ckpt retrained_hemi_max=$O/pn_sem3d_noaug/best_val_checkpoint.pth \
    --out evaluation/pluckernet/flip_sweep/flip_$f.json
done
