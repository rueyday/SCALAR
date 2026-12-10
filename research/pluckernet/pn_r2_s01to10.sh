#!/bin/bash
# Fair PlueckerNet, scale 0.1-10 (Ruey 2026-12-04: "Train a 0.1 -10"): = pn_r2_s01to1.sh with --smax 10 -- per-map LS centring +
# largest-component sign rule, each pair's GT rotation angle x2, cloud 2 scaled log-uniform [0.1, 10], train AND valid, 150 epochs.
# Then the slide-15 sweeps (evaluation/pluckernet/slide_inv/run.sh protocol) with this model as pn_fair10 -> slide_inv/s10/.
cd "$(dirname "$0")/../.."
R=$PWD; PY=$HOME/miniconda3/envs/torch5090/bin/python; N=pn_sem3d_se3_centre_r2_s01to10
PN_ROT_SCALE=2 PN_SIGN_RULE=largest OMP_NUM_THREADS=2 nice -n 10 $PY -u research/pluckernet/train_pn_centre_rot.py --name $N \
  --smin 0.1 --smax 10 --max_rot_deg 0 --canon 1 --epochs 150 --workers 3 --gpu_mem_frac 0.3 --resume >> evaluation/pluckernet/$N.log 2>&1
O=third_party/PlueckerNet/output/semantic3D; S=third_party/ScalePluckerNet/output/semantic3D; D=evaluation/pluckernet/slide_inv/s10; mkdir -p $D
CK="--ckpt pn_fair10=pncentre:$O/$N/best_val_checkpoint.pth --ckpt pn_fair=pncentre:$O/pn_sem3d_se3_centre_r2_s01to1/best_val_checkpoint.pth"
for L in 0 -2 -1.5 -1 -0.5 0.5 1 2 3; do
  $PY -u research/pluckernet/eval_sem3d.py --flip 0.5 --seeds 1 --scale_level=$L $CK --out $D/scale_L$L.json >> $D/eval.log 2>&1
done
for A in 30 60 90 120 150 180; do
  $PY -u research/pluckernet/eval_sem3d.py --flip 0.5 --seeds 1 --rot_deg $A $CK --out $D/rot_$A.json >> $D/eval.log 2>&1
done
echo "[$(date +%T)] DONE" >> $D/eval.log
