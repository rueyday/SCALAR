#!/usr/bin/env bash
# Does adding Replica help? (Ruey 2026-11-29: "after 144 see if adding replica can help").  Pack synthetic_mp3d3 = MP3D v1 + diverse +
# Replica (valid = v144's 4 MP3D houses, fixed), then hp_rep_lr3e5 = the hp_lr3e5 arm exactly (v124 init, lr 3e-5, 8 epochs) on it, so the
# only difference from hp_lr3e5 is the Replica pairs (+ the 2 rebuilt MP3D walks). Scored by hp-eval (output symlinked into synthetic_mp3d2/).
R=/home/rueyday/scale-aware-cross-modal-registration; SPN=$R/third_party/ScalePluckerNet; PY=~/miniconda3/envs/torch5090/bin/python
exec >> $R/evaluation/hp_mp3d/hp_rep_lr3e5.log 2>&1
cd $R/data_prep/mp3d
[ -d $SPN/dataset/synthetic_mp3d3_train/packed_v1 ] || $PY pack_mp3d.py --name synthetic_mp3d3 --k 8 --pairs pairs,pairs_div,replica/pairs_div || exit 1
mkdir -p $SPN/output/synthetic_mp3d3/hp_rep_lr3e5; ln -sfn ../synthetic_mp3d3/hp_rep_lr3e5 $SPN/output/synthetic_mp3d2/hp_rep_lr3e5
HP_DS=synthetic_mp3d3 exec /usr/bin/bash $R/research/fullrange_sp/runs/hp_mp3d_train.sh hp_rep_lr3e5 8 3e-5
