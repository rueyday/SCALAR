#!/usr/bin/env bash
cd /home/rueyday/scale-aware-cross-modal-registration/data_prep/hm3d; PY=~/miniconda3/envs/torch5090/bin/python
exec >> ../../evaluation/hm3d/pilot.log 2>&1
export MP3D_CPUS=8-15,18-23
$PY -u build_hm3d.py ref --houses TEEsavR23oF,HaxA7YrQdEC --procs 2 && $PY -u build_hm3d.py walks --houses TEEsavR23oF,HaxA7YrQdEC --walks 2 --procs 2
echo "pilot exit $?"
