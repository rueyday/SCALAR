#!/bin/bash
# Fair PlueckerNet (Ruey 2026-12-04: "make the pluckernet with 0.1 to 1 scale 180 rotation (x2)"): per-map LS centring + largest-component
# sign rule (train_pn_centre_rot.py), each pair's GT rotation angle x2 (Semantic3D train 4-164 deg), cloud 2 scaled log-uniform [0.1, 1],
# train AND valid.  150 epochs (the x1.5 runs peaked at ep 78-94).  Waits for spn-softrot (two-training limit).  Then top-200 at rotation x2,
# half the signs flipped, scales 1x / 0.32x / 0.1x / 0.03x, vs ours (v124 fine-tuned, from-scratch arms).
cd "$(dirname "$0")/../.."
while systemctl --user is-active -q spn-rotrank || systemctl --user is-active -q spn-softrot; do sleep 30; done
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; N=pn_sem3d_se3_centre_r2_s01to1
PN_ROT_SCALE=2 PN_SIGN_RULE=largest OMP_NUM_THREADS=2 nice -n 10 $PY -u research/pluckernet/train_pn_centre_rot.py --name $N \
  --smin 0.1 --smax 1 --max_rot_deg 0 --canon 1 --epochs 150 --workers 3 --gpu_mem_frac 0.3 --resume >> evaluation/pluckernet/$N.log 2>&1
O=third_party/PlueckerNet/output/semantic3D; S=third_party/ScalePluckerNet/output/semantic3D; D=evaluation/pluckernet/r2_scale; mkdir -p $D
for L in 0 -0.5 -1 -1.5; do
  $PY -u research/pluckernet/eval_sem3d.py --rot_scale 2 --flip 0.5 --seeds 1 --scale_level=$L \
    --ckpt pn_r2_s01to1=pncentre:$O/$N/best_val_checkpoint.pth \
    --ckpt pn_r15_s01to10=pncentre:$O/pn_sem3d_se3_centre_r15_s01to10/best_val_checkpoint.pth \
    --ckpt ours_v124ft=spn:$S/spn_sem3d_v124ft/best_val_checkpoint.pth \
    --ckpt ours_shipped_scratch=spn:$S/spn_sem3d_fair_scratch/best_val_checkpoint.pth \
    --out $D/L$L.json >> $D/eval.log 2>&1
done
echo "[$(date +%T)] PN r2 DONE" >> $D/eval.log
