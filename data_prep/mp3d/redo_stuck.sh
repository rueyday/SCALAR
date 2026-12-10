#!/usr/bin/env bash
# Rebuild the two diverse walks skipped 2026-11-30 (render deadlock): jh4fc5c5qoQ_d46/d47. build_diverse.py only does walks without a done marker.
cd /home/rueyday/scale-aware-cross-modal-registration/data_prep/mp3d
MP3D_CPUS=8-15,18-23 timeout 7200 nice -n 15 ~/miniconda3/envs/torch5090/bin/python -u build_diverse.py --houses jh4fc5c5qoQ --walks 48 --procs 1 \
  >> ../../evaluation/mp3d/redo_stuck.log 2>&1
echo "[$(date '+%F %T')] exit $?" >> ../../evaluation/mp3d/redo_stuck.log
