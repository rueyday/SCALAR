#!/bin/bash
cd /home/rueyday/scale-aware-cross-modal-registration
while systemctl --user is-active -q spires-var1; do sleep 30; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate torch5090
export OMP_NUM_THREADS=1
echo "[$(date '+%F %T')] merging pr6k32"
python research/studies/spires_ref/make_merged.py ref_cells_pr6k32_c15 test_data/spires/variants_src/pr6k32m
research/studies/spires_ref/run_variants.sh pr6k32m=variants_src/pr6k32m
