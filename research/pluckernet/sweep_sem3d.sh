#!/bin/bash
# PlueckerNet vs ScalePluckerNet on Semantic3D (their valid split): their protocol, then scale / rotation / noise sweeps.
# Case 1 = their outdoor weights, case 2 = their architecture trained with scale 1-10, v102 = our shipped matcher.
#   systemd-run --user --unit sem3d_sweep -p MemoryMax=24G -p OOMPolicy=continue research/pluckernet/sweep_sem3d.sh
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-~/miniconda3/envs/torch5090/bin/python}
E=research/pluckernet/eval_sem3d.py
O=${OUT:-evaluation/pluckernet/sem3d_sweep}
mkdir -p "$O"
exec > "$O/sweep.log" 2>&1
CK=(--ckpt pn_outdoor=outdoor
    --ckpt case2=third_party/PlueckerNet/output/semantic3D/pn_sem3d_s1to10r90/best_val_checkpoint.pth
    --ckpt v102=spn:third_party/ScalePluckerNet/output/synthetic_fsp5q8k/v102_fsp5q8k_live/best_val_checkpoint.pth)
$PY $E "${CK[@]}" --flip 0 --out $O/their_protocol.json
for L in 0 0.5 1 1.5 2 2.5 3; do $PY $E "${CK[@]}" --scale_level $L --out $O/scale_L$L.json; done
for r in 30 60 90 120 150 180; do $PY $E "${CK[@]}" --rot_deg $r --out $O/rot_$r.json; done
$PY $E "${CK[@]}" --dir_deg 1 --pos_frac 0.005 --outlier 0.1 --out $O/noise_low.json
$PY $E "${CK[@]}" --dir_deg 2 --pos_frac 0.01 --outlier 0.3 --out $O/noise_mid.json
$PY $E "${CK[@]}" --dir_deg 4 --pos_frac 0.02 --outlier 0.5 --out $O/noise_high.json
echo DONE
